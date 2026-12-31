"""Store solved queries by module so a scorer can map just the rows it needs."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor

from bergson.config import PreprocessConfig, ScoreConfig
from bergson.utils.utils import convert_dtype_to_np


class LowRankQueryIndex:
    """Map each factor as a contiguous block of query rows.

    Workers write disjoint rows of the same file. Left factors are stored
    transposed so the scorer can flatten the query and rank dimensions.
    """

    def __init__(self, path: Path, info: dict, *, create: bool = False):
        self.rank = info["query_rank"]
        self.shapes = info["module_shapes"]
        self.num_queries = info["num_grads"]
        dtype = getattr(torch, info["base_dtype"], None)
        if dtype is None or dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.float64,
        ):
            raise ValueError("Invalid query factor dtype")
        sizes = {}
        for name, (o, i) in self.shapes.items():
            if min(o, i) <= self.rank:
                sizes[name] = [(o * i,)]
            else:
                sizes[name] = [(self.rank, o), (self.rank, i)]
        nbytes = (
            self.num_queries
            * dtype.itemsize
            * sum(
                torch.Size(shape).numel()
                for blocks in sizes.values()
                for shape in blocks
            )
        )
        data = path / "query_factors.bin"
        if create:
            if not dist.is_initialized() or dist.get_rank() == 0:
                path.mkdir(parents=True, exist_ok=True)
                with data.open("wb") as f:
                    f.truncate(nbytes)
                (path / "info.json").write_text(json.dumps(info, indent=2))
            if dist.is_initialized():
                dist.barrier()
        if data.stat().st_size != nbytes:
            raise ValueError(f"Wrong size for {data}, expected {nbytes} bytes")
        self.dtype = dtype
        self.buffer = np.memmap(data, mode="r+" if create else "c", dtype=np.uint8)
        flat = torch.from_numpy(self.buffer).view(dtype)
        self.blocks: dict[str, list[Tensor]] = {}
        offset = 0
        for name, shapes in sizes.items():
            self.blocks[name] = []
            for shape in shapes:
                count = self.num_queries * torch.Size(shape).numel()
                block = flat.narrow(0, offset, count).view(self.num_queries, *shape)
                self.blocks[name].append(block)
                offset += count

    @classmethod
    def create(
        cls,
        path: Path,
        shapes: Mapping[str, Sequence[int]],
        num_queries: int,
        rank: int,
        dtype: torch.dtype,
        full_svd: bool,
    ):
        return cls(
            path,
            {
                "num_grads": num_queries,
                "module_shapes": dict(sorted(shapes.items())),
                "base_dtype": convert_dtype_to_np(dtype).name,
                "query_rank": rank,
                "query_full_svd": full_svd,
            },
            create=True,
        )

    def write(self, indices: list[int], gradients: dict[str, tuple[Tensor, ...]]):
        ids = torch.tensor(indices, dtype=torch.long, device="cpu")
        for name, values in gradients.items():
            for dest, value in zip(self.blocks[name], values, strict=True):
                dest.index_copy_(0, ids, value)

    def directions(self, modules: list[str], query_range: tuple[int, int] | None):
        start, end = query_range or (0, self.num_queries)
        if not 0 <= start < end <= self.num_queries:
            raise ValueError("Invalid query range")
        dense, factors = {}, {}
        for name in modules:
            blocks = self.blocks[name]
            if len(blocks) == 1:
                dense[name] = blocks[0][start:end]
            else:
                left, right = blocks
                factors[name] = left[start:end].mT, right[start:end]
        return dense, factors, end - start


def load_low_rank_queries(
    score_cfg: ScoreConfig,
    preprocess_cfg: PreprocessConfig,
    info: dict,
    query_range: tuple[int, int] | None,
):
    """Use saved factors as is. They already include the inverse Hessian."""
    if score_cfg.query_rank not in (None, info["query_rank"]):
        raise ValueError(
            "query_rank differs from the saved query rank. Rebuild the query index."
        )
    if score_cfg.query_full_svd and not info["query_full_svd"]:
        raise ValueError(
            "Rebuild the query index with query_full_svd to use exact SVD."
        )
    if (
        preprocess_cfg.hessian_path
        or preprocess_cfg.unit_normalize
        or preprocess_cfg.aggregation != "none"
    ):
        raise ValueError(
            "Saved low-rank queries are already preconditioned. "
            "Use unnormalized queries without aggregation."
        )
    index = LowRankQueryIndex(Path(score_cfg.query_path), info)
    if not score_cfg.modules:
        score_cfg.modules = list(index.shapes)
    return index.directions(score_cfg.modules, query_range)
