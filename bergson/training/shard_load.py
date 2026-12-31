"""Read each rank's own shard of a checkpoint, so no rank holds a whole model."""

from __future__ import annotations

import json
import math
import zlib
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import (
    MergeModulelist,
    WeightConverter,
    WeightRenaming,
    dot_natural_key,
    rename_source_key,
)

INDEX_NAME = "model.safetensors.index.json"

SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def chunk_bounds(n: int, world: int, rank: int) -> tuple[int, int]:
    """Bounds of ``rank``'s piece of dim 0 under ``Shard(0)`` (``torch.chunk``)."""
    per = (n + world - 1) // world
    start = min(rank * per, n)
    return start, min(start + per, n)


def checkpoint_key(path: str) -> str:
    """Checkpoint name for a PEFT-wrapped parameter path."""
    path = path.removeprefix("base_model.model.")
    return path.replace(".base_layer.", ".")


def lora_init(
    path: str, shape: torch.Size, dtype: torch.dtype, seed: int = 0
) -> torch.Tensor:
    """PEFT's LoRA init, seeded by the run seed and the path so every rank, with
    or without FSDP, builds the same one."""
    out = torch.empty(shape, dtype=dtype)
    if ".lora_B" in path or "lora_embedding_B" in path:
        return out.zero_()

    # kaiming_uniform_(a=sqrt(5))
    fan_in = shape[1] if len(shape) > 1 else shape[0]
    bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
    gen = torch.Generator().manual_seed(zlib.crc32(f"{seed}:{path}".encode()))
    return out.uniform_(-bound, bound, generator=gen)


class ShardReader:
    """Serves one rank's slice of each parameter from a safetensors checkpoint."""

    def __init__(self, model_path: str | Path, world: int, rank: int, seed: int = 0):
        self.world = world
        self.rank = rank
        self.seed = seed
        root = Path(model_path)
        if not root.is_dir():
            from huggingface_hub import snapshot_download

            root = Path(
                snapshot_download(
                    str(model_path), allow_patterns=["*.safetensors", "*.json"]
                )
            )
        self.root = root

        index = root / INDEX_NAME
        if index.exists():
            self.weight_map: dict[str, str] = json.loads(index.read_text())[
                "weight_map"
            ]
        else:
            files = sorted(root.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"no safetensors checkpoint under {root}")
            self.weight_map = {}
            for f in files:
                with safe_open(f, framework="pt") as handle:
                    for key in handle.keys():
                        self.weight_map[key] = f.name
        self._open: dict[str, object] = {}
        # Parameters transformers builds from checkpoint tensors of other names
        self.sources: dict[str, list[str]] = {}
        self.stacked: set[str] = set()
        self.unreadable: set[str] = set()

    def map_names(self, model: torch.nn.Module) -> None:
        """Find the checkpoint tensors of each parameter of ``model`` that
        transformers stores under another name: renamed, or one tensor per
        expert that it stacks into a single parameter."""
        transforms = get_model_conversion_mapping(model)  # type: ignore[arg-type]
        renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
        converters = [t for t in transforms if isinstance(t, WeightConverter)]
        names = model.state_dict()
        prefix = getattr(model, "base_model_prefix", None)

        for key in sorted(self.weight_map, key=dot_natural_key):
            name, pattern = rename_source_key(key, renamings, converters, prefix, names)
            if name == key:
                continue
            self.sources.setdefault(name, []).append(key)
            if pattern is None:
                continue
            (converter,) = [c for c in converters if pattern in c.source_patterns]
            operations = converter.operations
            if len(operations) == 1 and isinstance(operations[0], MergeModulelist):
                if operations[0].dim == 0:
                    self.stacked.add(name)
                    continue
            self.unreadable.add(name)

    def _handle(self, filename: str):
        if filename not in self._open:
            self._open[filename] = safe_open(
                self.root / filename, framework="pt"
            ).__enter__()
        return self._open[filename]

    def close(self) -> None:
        for handle in self._open.values():
            handle.__exit__(None, None, None)  # type: ignore[attr-defined]
        self._open.clear()

    def covers(self, model: torch.nn.Module) -> bool:
        """Whether every parameter of ``model`` can be read from the checkpoint
        a slice at a time, or is a new adapter's."""
        params = dict(model.named_parameters())
        keys = [checkpoint_key(path) for path in params]
        return (
            not self.unreadable.intersection(keys)
            and all(param.ndim > 0 for param in params.values())
            and all(
                key in self.weight_map or key in self.sources or ".lora_" in key
                for key in keys
            )
        )

    def fill(self, model: torch.nn.Module, device: torch.device | str) -> None:
        """Move a model built on meta and sharded by ``fully_shard`` to ``device``
        and give each parameter this rank's slice of the checkpoint."""
        model._apply(lambda t: torch.empty_like(t, device=device) if t.is_meta else t)
        with torch.no_grad():
            for path, param in model.named_parameters():
                param.to_local().copy_(self.local(path, param))  # type: ignore[attr-defined]

    def load_buffers(self, model: torch.nn.Module) -> None:
        """Copy the buffers stored in the checkpoint, such as the correction bias
        of an expert router, which every rank holds whole."""
        with torch.no_grad():
            for path, buffer in model.named_buffers():
                key = checkpoint_key(path)
                key = self.sources.get(key, [key])[0]
                if key in self.weight_map:
                    buffer.copy_(self._tensor(key))

    def local(self, path: str, param: torch.Tensor) -> torch.Tensor:
        """This rank's dim-0 slice of ``path``, on ``param``'s dtype."""
        lo, hi = chunk_bounds(param.shape[0], self.world, self.rank)
        key = checkpoint_key(path)

        if key in self.stacked:
            # One tensor per index of dim 0
            parts = [self._tensor(source) for source in self.sources[key][lo:hi]]
            if not parts:
                return torch.empty(0, *param.shape[1:], dtype=param.dtype)
            return torch.stack(parts).to(param.dtype)

        key = self.sources.get(key, [key])[0]
        filename = self.weight_map.get(key)
        if filename is None:
            if ".lora_" not in path:
                raise KeyError(f"{key} is not in the checkpoint {self.root}")
            full = lora_init(path, param.shape, param.dtype, self.seed)
            return full[lo:hi].clone()

        sliced = self._handle(filename).get_slice(key)[lo:hi]  # type: ignore[attr-defined]
        return sliced.to(param.dtype).contiguous()

    def stored_dtype(self, path: str) -> torch.dtype | None:
        """Return the dtype of the tensor stored for the parameter named ``path``,
        or ``None`` if it is missing or its parts have different dtypes."""
        key = checkpoint_key(path)
        dtypes = {
            self._handle(self.weight_map[source]).get_slice(source).get_dtype()  # type: ignore[attr-defined]
            for source in self.sources.get(key, [key])
            if source in self.weight_map
        }
        return SAFETENSORS_DTYPES.get(dtypes.pop()) if len(dtypes) == 1 else None

    def _tensor(self, key: str) -> torch.Tensor:
        return self._handle(self.weight_map[key]).get_tensor(key)  # type: ignore[attr-defined]


def materialize_buffers(model, config, device) -> None:
    """Rebuild the buffers (e.g. rotary tables) of a model built on meta, as they
    are before ``ShardReader.load_buffers`` copies the stored ones."""
    for module in model.modules():
        meta_names = [
            name
            for name, buf in module._buffers.items()
            if buf is not None and buf.is_meta
        ]
        if not meta_names:
            continue
        rebuilt = type(module)(config=config)
        for name in meta_names:
            source = rebuilt._buffers[name]
            if source is None or source.is_meta:
                raise RuntimeError(
                    f"could not rebuild buffer {name} on {type(module).__name__}"
                )
            module._buffers[name] = source.to(device)
