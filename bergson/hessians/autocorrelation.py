import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from datasets import Dataset
from jaxtyping import Float
from torch import Tensor

from bergson.collector.collector import HookCollectorBase
from bergson.process_autocorrelation import process_autocorrelation_matrices


@dataclass(kw_only=True)
class AutocorrelationCollector(HookCollectorBase):
    """Fit a per-module autocorrelation Hessian approximation.

    For each target module this accumulates the per-example gradient Gram
    ``H = Σ_n vec(g_n)ᵀ vec(g_n)`` and eigendecomposes it in ``teardown`` via
    :func:`process_autocorrelation_matrices`.
    """

    data: Dataset
    """The dataset the Hessian is fit on (its row count — documents, or
    tokens under ``attribute_tokens`` — normalizes the Gram)."""

    path: str
    """Directory the fitted GradientProcessor is saved to."""

    def setup(self) -> None:
        assert self.processor.projection_target != "global", (
            "Autocorrelation Hessian fitting requires per-module projection; "
            "projection_target='global' sums all modules into a single key and "
            "has no per-module Hessian."
        )

    @HookCollectorBase.split_attention_heads
    def backward_hook(self, module: nn.Module, g: Float[Tensor, "N S O"]):
        """Accumulate the per-module per-example gradient Gram ``PᵀP``."""
        name: str = module._name  # type: ignore[assignment]
        P = self._compute_gradient(module, g).float()
        if name in self.processor.hessians:
            self.processor.hessians[name].addmm_(P.mT, P)
        else:
            self.processor.hessians[name] = P.mT @ P

    def process_batch(self, indices: list[int], **kwargs):
        """No per-batch output; the Gram accumulates directly on the processor."""
        return

    def grad_sizes(self) -> dict[str, int]:
        """The side length of each Gram, by key."""
        return {name: math.prod(s) for name, s in self.shapes().items()}

    def state_dict(self) -> dict:
        """The running Grams this rank holds, so an interrupted pass can
        resume."""
        return {"hessians": self.processor.hessians}

    def load_state_dict(self, state: dict) -> None:
        """Restore Grams saved by :meth:`state_dict`."""
        saved, sizes = state["hessians"], self.grad_sizes()
        # Each Gram is created, on the model's device, the first time its
        # hooks run.
        if not saved.keys() <= sizes.keys():
            raise ValueError("Saved hessians modules do not match this fit")
        for name, gram in saved.items():
            if gram.shape != (sizes[name], sizes[name]):
                raise ValueError(f"Saved hessians for {name} has another shape")
        # On each module's device, which differ when the model is split.
        first = next(self.model.parameters()).device
        self.processor.hessians = {
            name: gram.to(
                self.target_info[name][0] if name in self.target_info else first
            )
            for name, gram in saved.items()
        }

    def teardown(self):
        """Reduce/eigendecompose the accumulated Grams and save the processor."""
        if self.processor.hessians:
            process_autocorrelation_matrices(
                self.processor,
                self.processor.hessians,
                self.num_rows(self.data),
                self.grad_sizes(),
                self.rank,
            )
        if self.rank == 0:
            self.processor.save(Path(self.path))


@dataclass(kw_only=True)
class JointAutocorrelationCollector(AutocorrelationCollector):
    """The autocorrelation Hessian under ``projection_target="global"``: one
    ``[k, k]`` Gram over the summed projected gradient, the TRAK kernel
    ``Phi^T Phi``, accumulated under the key ``"joint"`` once the batch's
    modules have all added their share.
    """

    def setup(self) -> None:
        """The global projection is what this Gram is over, so skip the
        per-module check in the base class."""

    @HookCollectorBase.split_attention_heads
    def backward_hook(self, module: nn.Module, g: Float[Tensor, "N S O"]):
        """Keep this module's projected per-example gradient until the batch ends."""
        name: str = module._name  # type: ignore[assignment]
        grads = self._module_gradient(module, g)
        if self.accumulate_global_projection(name, grads):
            return
        self.mod_grads[name] = self._materialize_gradient(grads).float()

    def process_batch(self, indices: list[int], **kwargs):
        """Concatenate the batch's module gradients and add their Gram."""
        # On the first module's device, when the model is split across GPUs.
        device = next(iter(self.mod_grads.values())).device
        G = torch.cat(
            [self.mod_grads[name].to(device, torch.float32) for name in self.shapes()],
            dim=1,
        )
        if "joint" in self.processor.hessians:
            self.processor.hessians["joint"].addmm_(G.mT, G)
        else:
            self.processor.hessians["joint"] = G.mT @ G
        self.mod_grads.clear()

    def grad_sizes(self) -> dict[str, int]:
        """The side length of the joint Gram."""
        return {"joint": sum(math.prod(s) for s in self.shapes().values())}
