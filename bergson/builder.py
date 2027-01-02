from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from datasets import Dataset

from .config.config import PreprocessConfig
from .data import (
    column_offsets,
    compute_num_token_grads,
    create_index,
    create_token_index,
    get_span_rows,
)
from .hessians.preconditioner import (
    JointDensePreconditioner,
    Preconditioner,
    load_preconditioner,
)
from .process_grads import normalize_flat_grad
from .utils.utils import convert_dtype_to_np, current_device, tensor_to_numpy

_EPS_SQ = torch.finfo(torch.float32).eps ** 2


def _preprocess(
    mod_grads: dict[str, torch.Tensor],
    grad_sizes,
    preconditioner: Preconditioner | None,
    do_normalize: bool,
) -> torch.Tensor:
    """Precondition, concatenate, and optionally unit-normalize gradients."""
    if preconditioner is not None:
        mod_grads = preconditioner.apply(mod_grads)
    grads = torch.cat([mod_grads[m] for m in grad_sizes.keys()], dim=-1)

    if do_normalize:
        inv_norms = grads.pow(2).sum(dim=-1).clamp_min_(_EPS_SQ).rsqrt().unsqueeze(1)
        grads = grads * inv_norms

    return grads


class Builder:
    """Gradient index writer.

    Handles all combinations of storage (disk / in-memory) and
    granularity (per-sequence / per-span / per-token), with optional
    preconditioning and aggregation.

    Parameters
    ----------
    data : Dataset
        The dataset being indexed.
    grad_sizes : dict[str, int]
        Per-module gradient dimensions.
    dtype : torch.dtype
        Torch dtype for the gradients.
    preprocess_cfg : PreprocessConfig
        Preconditioning, normalization, and aggregation settings.
    attribute_tokens : bool
        Per-token gradients instead of per-example.
    span_column : str | None
        When set, per-span gradients instead of per-example, over the spans
        this column of ``data`` holds.
    path : Path | None
        When given, write to a memory-mapped file on disk.
        When ``None``, store in a plain numpy array.
    """

    grad_buffer: np.ndarray

    def __init__(
        self,
        data: Dataset,
        grad_sizes: dict[str, int],
        dtype: torch.dtype,
        preprocess_cfg: PreprocessConfig,
        *,
        attribute_tokens: bool = False,
        span_column: str | None = None,
        path: Path | None = None,
    ):
        self.grad_sizes = grad_sizes
        self.num_items = len(data)
        self.preprocess_cfg = preprocess_cfg
        total_grad_dim = sum(grad_sizes.values())

        # ── Device & precomputed hessian ──────────────────────────────────────
        self.device = device = current_device()
        self.preconditioner = load_preconditioner(
            preprocess_cfg.hessian_path,
            inversion_cfg=preprocess_cfg.inversion_cfg,
            power=-0.5 if preprocess_cfg.unit_normalize else -1.0,
            ev_correction=preprocess_cfg.ev_correction,
            device=device,
        )

        # Without a whole-gradient step, each module's gradients can be added to
        # the aggregate as soon as they exist, so no batch of them is kept.
        self.streaming = (
            preprocess_cfg.aggregation != "none"
            and not preprocess_cfg.unit_normalize
            and not isinstance(self.preconditioner, JointDensePreconditioner)
        )
        self.offsets_by_module = column_offsets(grad_sizes)

        # ── Aggregation buffer (sequence-level only) ─────────────────────
        if preprocess_cfg.aggregation != "none":
            np_dtype = np.float32
            num_grads = 1
            self.in_memory_grad_buffer: torch.Tensor | None = torch.zeros(
                (1, total_grad_dim),
                dtype=torch.float32,
                device=device,
            )
        else:
            np_dtype = convert_dtype_to_np(dtype)
            num_grads = self.num_items
            self.in_memory_grad_buffer = None

        # ── Gradient buffer (disk or memory, sequence, span or token) ────
        if attribute_tokens or span_column is not None:
            spans = None
            if span_column is None:
                self.num_token_grads = compute_num_token_grads(data)
            else:
                self.num_token_grads, spans = get_span_rows(data, span_column)
            if path is not None:
                self.grad_buffer, self.offsets = create_token_index(
                    path,
                    self.num_token_grads,
                    grad_sizes,
                    np_dtype,
                    spans,
                )
            else:
                self.offsets = np.zeros(
                    len(self.num_token_grads) + 1,
                    dtype=np.int64,
                )
                np.cumsum(self.num_token_grads, out=self.offsets[1:])
                total_tokens = int(self.offsets[-1])
                self.grad_buffer = np.zeros(
                    (total_tokens, total_grad_dim),
                    dtype=np_dtype,
                )
            self._scatter_flat = self._scatter_flat_tokens
        else:
            self.num_token_grads = None
            self.offsets = None
            if path is not None:
                self.grad_buffer = create_index(
                    path,
                    num_grads=num_grads,
                    grad_sizes=grad_sizes,
                    dtype=np_dtype,
                )
            else:
                self.grad_buffer = np.zeros(
                    (num_grads, total_grad_dim),
                    dtype=np_dtype,
                )
            self._scatter_flat = self._scatter_flat_sequences

    # ── __call__ ─────────────────────────────────────────────────────────

    def __call__(
        self,
        indices: list[int],
        mod_grads: dict[str, torch.Tensor],
    ) -> None:
        # The collector moves gradients to the CPU without blocking, so wait for
        # the copies before reading them.
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        if self.preprocess_cfg.aggregation != "none":
            # Modules the collector streamed are already in the aggregate.
            if self.streaming:
                for name, g in mod_grads.items():
                    self.accumulate(name, g)
                return
            if self.preconditioner is not None:
                mod_grads = self.preconditioner.apply(mod_grads)
            if self.preprocess_cfg.unit_normalize:
                sq_norms = torch.stack(
                    [g.float().pow(2).sum(dim=-1) for g in mod_grads.values()]
                ).sum(dim=0)
                scale = sq_norms.clamp_min_(_EPS_SQ).rsqrt().unsqueeze(1)
                mod_grads = {name: g * scale for name, g in mod_grads.items()}
            for name in self.grad_sizes:
                self._add(name, mod_grads[name])
            return

        grads = _preprocess(
            mod_grads,
            self.grad_sizes,
            self.preconditioner,
            self.preprocess_cfg.unit_normalize,
        )

        self._scatter_flat(indices, grads)

    def accumulate(self, name: str, g: torch.Tensor) -> None:
        """Add one module's gradients for a batch to the aggregate."""
        assert self.streaming, "accumulate needs a builder that streams"
        if self.preconditioner is not None:
            g = self.preconditioner.apply({name: g})[name]
        self._add(name, g)

    def _add(self, name: str, g: torch.Tensor) -> None:
        assert self.in_memory_grad_buffer is not None
        lo, hi = self.offsets_by_module[name]
        self.in_memory_grad_buffer[0, lo:hi] += g.sum(dim=0).to(
            dtype=torch.float32, device=self.in_memory_grad_buffer.device
        )

    # ── Scatter strategies ───────────────────────────────────────────────

    def _scatter_flat_sequences(
        self,
        indices: list[int],
        grads: torch.Tensor,
    ) -> None:
        self.grad_buffer[indices] = tensor_to_numpy(grads.cpu())

    def _scatter_flat_tokens(
        self,
        indices: list[int],
        grads: torch.Tensor,
    ) -> None:
        assert self.num_token_grads is not None and self.offsets is not None
        per_example_lengths = self.num_token_grads[indices]
        g_np = tensor_to_numpy(grads.cpu())

        row = 0
        for idx, sl in zip(indices, per_example_lengths):
            buf_start = int(self.offsets[idx])
            buf_end = int(self.offsets[idx + 1])
            self.grad_buffer[buf_start:buf_end] = g_np[row : row + sl]
            row += sl

    # ── Lifecycle ────────────────────────────────────────────────────────

    def flush(self) -> None:
        if isinstance(self.grad_buffer, np.memmap):
            self.grad_buffer.flush()

    def teardown(self) -> None:
        self.flush()

        if self.preprocess_cfg.aggregation == "none":
            # Gather in-memory data from other ranks
            if dist.is_initialized() and not isinstance(self.grad_buffer, np.memmap):
                dist.all_reduce(
                    torch.from_numpy(self.grad_buffer),
                    op=dist.ReduceOp.SUM,
                )
            return

        assert self.in_memory_grad_buffer is not None

        if dist.is_initialized():
            dist.reduce(
                self.in_memory_grad_buffer,
                dst=0,
                op=dist.ReduceOp.SUM,
            )

        if self.preprocess_cfg.aggregation == "mean":
            self.in_memory_grad_buffer /= self.num_items

        if self.preprocess_cfg.normalize_aggregated_grad:
            self.in_memory_grad_buffer = normalize_flat_grad(
                self.in_memory_grad_buffer,
                self.in_memory_grad_buffer.device,
            )

        self.in_memory_grad_buffer = self.in_memory_grad_buffer.cpu()

        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            self.grad_buffer[:] = tensor_to_numpy(self.in_memory_grad_buffer).astype(
                self.grad_buffer.dtype
            )
