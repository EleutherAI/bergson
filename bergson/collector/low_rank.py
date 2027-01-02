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

# Limit the number of solved FP32 gradients retained for one decomposition.
MAX_EXPERT_SVD_ELEMENTS = 1 << 25


def _expert_svd(solved: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """Compress [experts, queries, out, in] independently, returning L.T and R.

    Match torch.svd_lowrank's two power iterations and one random sketch per
    call. A single call on the stacked gradients would share the same sketch
    across experts and change the random stream for subsequent modules.
    """
    wide = solved.size(-2) < solved.size(-1)
    a = solved.mT if wide else solved
    sketches = torch.stack(
        [
            torch.randn(a.size(-1), rank, device=a.device, dtype=a.dtype)
            for _ in range(len(a))
        ]
    )
    q = torch.linalg.qr(a @ sketches[:, None]).Q
    for _ in range(2):
        q = torch.linalg.qr(a.mT @ q).Q
        q = torch.linalg.qr(a @ q).Q

    # Factor the projected matrix B = Q.T @ A as T.T @ P.T. Only the
    # rank x rank core needs an SVD, even for very wide projections.
    p, t = torch.linalg.qr((q.mT @ a).mT)
    u, s, vh = torch.linalg.svd(t.mT, full_matrices=False)
    left, right = q @ u, vh @ p.mT
    if wide:
        left, right = right.mT, left.mT
    return (left.mT * s.unsqueeze(-1)).contiguous(), right.contiguous()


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

    @torch.no_grad()
    def collect_experts(self, names: list[str], grads: Tensor) -> None:
        if len(names) != len(grads):
            raise ValueError("Expected one gradient block per expert")
        _, n, o, i = grads.shape
        step = min(8, MAX_EXPERT_SVD_ELEMENTS // max(1, n * o * i))
        if self.full_svd or min(o, i) < 2 * self.query_rank or step < 2 or not n:
            for name, grad in zip(names, grads.unbind(), strict=True):
                self.collect(name, grad)
            return

        with torch.autocast(grads.device.type, enabled=False):
            for start in range(0, len(names), step):
                keys = names[start : start + step]
                if len(keys) == 1:
                    self.collect(keys[0], grads[start])
                    continue
                if len(set(keys)) != len(keys) or any(
                    k in self.mod_grads for k in keys
                ):
                    raise ValueError("Repeated expert needs accumulation before SVD")
                block = grads[start : start + step]
                solved = torch.stack(
                    [
                        self.fit.solve(k, self._materialize_gradient(g).float())
                        for k, g in zip(keys, block.unbind(), strict=True)
                    ]
                ).view(-1, n, o, i)
                parts = _expert_svd(solved, self.query_rank)
                left, right = (
                    x.to("cpu", self.index.dtype, non_blocking=True) for x in parts
                )
                self.mod_grads.update(zip(keys, zip(left.unbind(), right.unbind())))
                del solved, parts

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
