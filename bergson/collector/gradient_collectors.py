import math
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from datasets import Dataset, Value
from jaxtyping import Float
from torch import Tensor

from bergson.builder import Builder
from bergson.collector.collector import HookCollectorBase
from bergson.config import IndexConfig, PreprocessConfig
from bergson.gradients import OuterProductGradients
from bergson.hessians.expert_sums import ExpertGradients, attach_expert_sums
from bergson.hessians.preconditioner import (
    FactoredPreconditioner,
    is_factored_hessian,
)
from bergson.score.scorer import Scorer
from bergson.utils.utils import get_gradient_dtype


@dataclass(kw_only=True)
class GradientCollector(HookCollectorBase):
    """
    Collects per-sample gradients from model layers and writes them to disk.

    - For each forward/backward hook, we compute the gradient or a low-rank
      approximation via random projections, if cfg.projection_dim is set.
    - Supports normalization via Adam or Adafactor normalizers.
    """

    data: Dataset
    """The dataset being processed."""

    cfg: IndexConfig
    """Configuration for gradient index."""

    mod_grads: dict = field(default_factory=dict)
    """Temporary storage for gradients during a batch, keyed by module name."""

    preprocess_cfg: PreprocessConfig = field(default_factory=PreprocessConfig)
    """Configuration for gradient preprocessing."""

    builder: Builder | None = None
    """Handles writing gradients to disk. Created in setup() if save_index is True."""

    scorer: Scorer | None = None
    """Optional scorer for computing scores instead of building an index."""

    skip_index: bool = False
    """Collect gradients into ``mod_grads`` without writing an on-disk index
    (e.g. batch-size probing or gradient inspection). No effect when a
    ``scorer`` is set, since scoring already skips the index."""

    saved_losses: np.ndarray | None = None
    """Every document's loss in a file all ranks share, which keeps those of an
    interrupted run."""

    def setup(self) -> None:
        """
        Initialize collector state.

        Sets up a Builder for gradient storage if not using a Scorer.
        """
        assert isinstance(
            self.model.device, torch.device
        ), "Model device is not set correctly"

        self.attribute_tokens = self.cfg.attribute_tokens
        self.span_column = self.cfg.data.span_column
        self._batched: set[str] = set()

        if self.cfg.attribute_tokens or self.attribute_spans:
            assert (
                self.preprocess_cfg.aggregation == "none"
            ), "Per-token and per-span attribution are incompatible with reduce mode."

        self.save_dtype = get_gradient_dtype(self.model)
        self.lo = torch.finfo(self.save_dtype).min
        self.hi = torch.finfo(self.save_dtype).max

        self.per_doc_losses = torch.full(
            (len(self.data),),
            device=self.model.device,
            dtype=torch.float32,
            fill_value=0.0,
        )

        # Compute whether we need to save the index
        self.save_index = self.scorer is None and not self.skip_index

        builder_cfg = self.preprocess_cfg
        if (
            self.processor.projection_target == "global"
            and builder_cfg.hessian_path
            and is_factored_hessian(builder_cfg.hessian_path)
        ):
            # Precondition each module with H^-1/2 before it is projected; the
            # projected gradients need nothing more. A dense Gram is over the
            # projected gradients, so the builder applies it after projection.
            self.projection_preconditioner = load_projection_preconditioner(
                builder_cfg, self.model.device
            )
            builder_cfg = replace(builder_cfg, hessian_path=None)

        if self.save_index:
            grad_sizes = {name: math.prod(s) for name, s in self.shapes().items()}
            self.builder = Builder(
                self.data,
                grad_sizes,
                self.save_dtype,
                builder_cfg,
                attribute_tokens=self.cfg.attribute_tokens,
                span_column=self.span_column,
                path=self.cfg.partial_run_path,
            )
        else:
            self.builder = None

    def batch_experts(self) -> set[str]:
        # Normalizers and attention heads are only handled for one module at a time.
        if self.processor.normalizers or self.attention_cfgs:
            return set()
        self._batched = attach_expert_sums(self, ExpertGradients)
        return self._batched

    @HookCollectorBase.split_attention_heads
    def backward_hook(self, module: nn.Module, g: Float[Tensor, "N S O"]):
        """Compute the per-sample gradient and store it for the index."""
        name: str = module._name  # type: ignore[assignment]
        self.collect(name, self._module_gradient(module, g))

    def collect(self, name: str, grads: OuterProductGradients | Tensor) -> None:
        """Project, score or store one module's per-sample gradients."""
        if self.accumulate_global_projection(name, grads):
            return

        if self.scorer is not None and self.scorer.streaming:
            if isinstance(grads, OuterProductGradients):
                self.scorer.accumulate(name, grads)
            else:
                P = self._materialize_gradient(grads)
                self.scorer.accumulate(name, P.to(dtype=self.save_dtype))
            return

        P = self._materialize_gradient(grads)
        if self.save_index and self.preprocess_cfg.aggregation == "none":
            # Asynchronously move the gradient to CPU and convert to the final
            # dtype
            self.mod_grads[name] = P.to(
                device="cpu", dtype=self.save_dtype, non_blocking=True
            )
        else:
            self.mod_grads[name] = P.to(dtype=self.save_dtype)

    def collect_experts(self, names: list[str], grads: Tensor) -> None:
        """Project, score or store the per-sample gradients [names, N, O, I] of
        several modules."""
        if self.processor.projection_target == "global":
            for name, grad in zip(names, grads.unbind()):
                self.collect(name, grad)
            return

        P = grads.flatten(2).clamp_(self.lo, self.hi)
        if self.scorer is not None and self.scorer.streaming:
            self.scorer.accumulate_modules(names, P.to(dtype=self.save_dtype))
            return

        if self.save_index and self.preprocess_cfg.aggregation == "none":
            P = P.to(device="cpu", dtype=self.save_dtype, non_blocking=True)
        self.mod_grads.update(zip(names, P.to(dtype=self.save_dtype).unbind()))

    def _collect_unrouted(self, num_documents: int) -> None:
        """Collect zero gradients for the experts no token was routed to, which are
        only needed if the batch's modules are kept apart or nothing was collected."""
        unrouted = sorted(self._batched - self.mod_grads.keys())
        if self.processor.projection_target == "global":
            unrouted = [] if "gradients" in self.mod_grads else unrouted[:1]
        elif self.scorer is not None and self.scorer.streaming:
            unrouted = [] if self.scorer.accumulating else unrouted[:1]
        if self._current_spans is not None:
            num_documents = len(self._current_spans[0])

        p = self.per_module_projection_dim
        for name in unrouted:
            _, (o, i), collect_bias = self.target_info[name]
            shape = (p, p) if p is not None else (o, i + collect_bias)
            zeros = torch.zeros(num_documents, *shape, dtype=self.save_dtype)
            self.collect(name, zeros.to(self.per_doc_losses.device))

    def process_batch(self, indices: list[int], **kwargs):
        """Process collected gradients for a batch and update losses."""
        losses = kwargs.get("losses")
        assert losses is not None, "losses must be provided in kwargs"

        self._collect_unrouted(len(indices))
        self.finalize_global_projection()

        if self.saved_losses is not None:
            self.saved_losses[indices] = losses.detach().float().cpu().numpy()
        if self.builder:
            self.builder(indices, self.mod_grads)
        if self.scorer:
            self.scorer(indices, self.mod_grads)
        self.mod_grads.clear()
        self.per_doc_losses[indices] = losses.detach().type_as(self.per_doc_losses)

    def teardown(self):
        """
        Finalize gradient collection, save results and flush/reduce the Builder.
        """
        assert isinstance(
            self.cfg, IndexConfig
        ), "cfg is required for GradientCollector"  # pleasing type checker
        if dist.is_initialized():
            dist.reduce(self.per_doc_losses, dst=0)
        doc_losses = self.per_doc_losses.cpu().numpy()
        if self.saved_losses is not None:
            doc_losses = np.array(self.saved_losses)

        if self.builder:
            self.builder.teardown()

        if self.rank == 0:
            if self.preprocess_cfg.aggregation != "none":
                # Create a new dataset with one row for each reduced gradient
                assert self.builder
                self.data = Dataset.from_list(
                    [
                        {"query_index": i}
                        for i in range(self.builder.grad_buffer.shape[0])
                    ]
                )
            else:
                if self.cfg.drop_columns:
                    self.data = self.data.remove_columns(["input_ids"])

                self.data = self.data.add_column(
                    "loss",
                    doc_losses,
                    feature=Value("float32"),
                    new_fingerprint="loss",
                )

            self.data.save_to_disk(str(self.cfg.partial_run_path / "data.hf"))

            self.processor.save(self.cfg.partial_run_path)


@dataclass(kw_only=True)
class TraceCollector(HookCollectorBase):
    """
    Collects gradient traces for influence function computation.

    Accumulates per-sample gradients across batches in memory (as lists per module).
    Designed for query-time gradient collection rather than index building.
    """

    mod_grads: dict = field(default_factory=lambda: defaultdict(list))
    """Accumulated grads per module. Maps module name to list of gradient tensors."""

    device: torch.device | str
    """Device to store collected gradients on."""

    dtype: torch.dtype
    """Dtype for stored gradients."""

    def setup(self) -> None:
        self.save_dtype = get_gradient_dtype(self.model)
        self.lo = torch.finfo(self.save_dtype).min
        self.hi = torch.finfo(self.save_dtype).max

    @HookCollectorBase.split_attention_heads
    def backward_hook(self, module: nn.Module, g: Float[Tensor, "N S O"]):
        """Compute and store the per-sample gradient."""
        name: str = module._name  # type: ignore[assignment]
        P = self._compute_gradient(module, g)

        # Store the gradient for later use
        self.mod_grads[name].append(P.to(self.device, self.dtype, non_blocking=True))

    def process_batch(self, indices: list[int], **kwargs):
        return

    def teardown(self):
        return


@dataclass(kw_only=True)
class StreamingGradientCollector(HookCollectorBase):
    """
    Lightweight collector for streaming gradient collection during training.

    Stores per-sample gradients in `mod_grads` dict for external consumers
    (e.g., callbacks) to process. Used for callback in huggingface.py
    """

    mod_grads: dict = field(default_factory=dict)

    dtype: torch.dtype
    """Dtype for stored gradients."""

    def setup(self) -> None:
        self.save_dtype = get_gradient_dtype(self.model)

        self.lo = torch.finfo(self.save_dtype).min
        self.hi = torch.finfo(self.save_dtype).max

    def teardown(self) -> None:
        pass

    def process_batch(self, indices: list[int], **kwargs) -> None:
        pass

    @HookCollectorBase.split_attention_heads
    def backward_hook(self, module: nn.Module, g: Float[Tensor, "N S O"]):
        """Compute per-sample gradient and store on CPU."""
        name: str = module._name  # type: ignore[assignment]
        P = self._compute_gradient(module, g)

        self.mod_grads[name] = P.to(
            device="cpu", dtype=self.save_dtype, non_blocking=True
        )


def load_projection_preconditioner(
    preprocess_cfg: PreprocessConfig, device: torch.device
) -> FactoredPreconditioner:
    """``H^-1/2`` of the factored Hessian at ``preprocess_cfg.hessian_path``, for
    preconditioning gradients before a global projection."""
    assert preprocess_cfg.hessian_path
    if not is_factored_hessian(preprocess_cfg.hessian_path):
        raise ValueError(
            "A global projection is preconditioned with a factored Hessian, but "
            f"{preprocess_cfg.hessian_path} is dense."
        )
    if preprocess_cfg.unit_normalize:
        raise ValueError(
            "unit_normalize is not supported with a preconditioned global projection."
        )
    return FactoredPreconditioner.from_path(
        preprocess_cfg.hessian_path,
        inversion_cfg=preprocess_cfg.inversion_cfg,
        power=-0.5,
        ev_correction=preprocess_cfg.ev_correction,
        device=device,
    )
