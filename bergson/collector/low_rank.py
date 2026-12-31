"""Apply the inverse Hessian and compress individual queries during backward."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from bergson.collector.gradient_collectors import GradientCollector
from bergson.gradients import OuterProductGradients
from bergson.hessians.preconditioner import MappedFactors
from bergson.score.low_rank_index import LowRankQueryIndex
from bergson.score.scorer import low_rank_query


@dataclass(kw_only=True)
class LowRankQueryCollector(GradientCollector):
    """Keep only the solved factors on CPU until the batch's row IDs are known."""

    query_rank: int
    full_svd: bool
    query_dtype: torch.dtype | None

    def setup(self):
        self.skip_index = True
        super().setup()
        cfg = self.preprocess_cfg
        assert cfg.hessian_path
        shapes = self.shapes()
        self.fit = MappedFactors(
            Path(cfg.hessian_path), cfg.inversion_cfg, cfg.ev_correction
        )
        for name, (o, i) in shapes.items():
            self.fit.check(name, o, i)
        self.index = LowRankQueryIndex.create(
            self.cfg.partial_run_path,
            shapes,
            len(self.data),
            self.query_rank,
            self.query_dtype or self.save_dtype,
            self.full_svd,
        )

    @torch.no_grad()
    def collect(self, name: str, grads: OuterProductGradients | Tensor) -> None:
        if name in self.mod_grads:
            raise ValueError(f"Repeated module {name} needs accumulation before SVD")
        flat = self._materialize_gradient(grads)
        o, i = self.index.shapes[name]
        with torch.autocast(flat.device.type, enabled=False):
            solved = self.fit.solve(name, flat.float())
            if min(o, i) <= self.query_rank:
                parts = (solved,)
            else:
                left, right = low_rank_query(
                    solved, (o, i), self.query_rank, self.full_svd
                )
                parts = (left.mT, right)
            self.mod_grads[name] = tuple(
                x.to("cpu", self.index.dtype, non_blocking=True) for x in parts
            )

    def collect_experts(self, names: list[str], grads: Tensor) -> None:
        for name, grad in zip(names, grads.unbind(), strict=True):
            self.collect(name, grad)

    def _collect_unrouted(self, num_documents: int) -> None:
        # Unrouted experts already have zero rows in the new file.
        missing = self.index.shapes.keys() - self.mod_grads.keys() - self._batched
        if missing:
            raise ValueError(f"Missing query gradients for {sorted(missing)}")

    def process_batch(self, indices: list[int], **kwargs):
        if self.per_doc_losses.is_cuda:
            torch.cuda.synchronize(self.per_doc_losses.device)
        self.index.write(indices, self.mod_grads)
        super().process_batch(indices, **kwargs)

    def teardown(self):
        self.index.buffer.flush()
        super().teardown()
