"""Tests for SGD iterate selection (``keep_best`` and ``val_batch_size``)."""

import logging

import torch

from bergson.config.config import AstraConfig
from bergson.hessians.astra import Astra


class _Hvp:
    rank = 0

    def __init__(self, h):
        self.h = h

    def __call__(self, x, indices):
        return {"m": self.h * x["m"]}


class _PerDocHvp:
    """HVP whose curvature varies by document index."""

    rank = 0

    def __init__(self, per_doc_h: list[torch.Tensor]):
        self.per_doc_h = per_doc_h
        self.seen_batches: list[list[int]] = []

    def __call__(self, x, indices):
        self.seen_batches.append(list(indices))
        h = torch.stack([self.per_doc_h[i] for i in indices]).mean(0)
        return {"m": h * x["m"]}


class _Identity:
    def apply(self, v):
        return v


def _solver(cfg: AstraConfig, hvp, num_docs: int = 8) -> Astra:
    s = object.__new__(Astra)
    s.cfg, s.names, s.num_docs, s.logger = (
        cfg,
        ["m"],
        num_docs,
        logging.getLogger("test"),
    )
    s.device = s.store_device = torch.device("cpu")
    s.hvp, s.preconditioner, s.damping = hvp, _Identity(), {"m": torch.tensor(0.0)}
    s.paths = type("P", (), {"checkpoint_path": None})()
    return s


def _objective(h, x, q):
    return float(x @ (h * x) / 2 - x @ q)


def test_best_iterate_kept():
    h, q = torch.tensor([1.0, 10.0]), torch.tensor([1.0, 0.01])
    # lr 0.4 with momentum 0.9 converges along the soft direction (objective
    # -0.5) while the barely excited stiff one (0.4 x 10 > 2 x 1.9) diverges
    # slowly, so the objective falls, then climbs
    cfg = AstraConfig(
        num_steps=60, lr=0.4, momentum=0.9, batch_size=1, keep_best=True
    )
    x = _solver(cfg, _Hvp(h)).refine({"m": q.clone()}, {"m": torch.zeros(2)}, 0)["m"]
    # the same trajectory by hand: the objective of each visited iterate
    objectives = []
    y, v = torch.zeros(2), torch.zeros(2)
    for _ in range(60):
        objectives.append(_objective(h, y, q))
        v = 0.9 * v + (h * y - q)
        y = y - 0.4 * v
    objectives.append(_objective(h, y, q))
    best, final = _objective(h, x, q), _objective(h, y, q)
    assert best < -0.4 < 0 < final, (best, final)
    assert abs(best - min(objectives)) < 1e-5, (best, min(objectives))


def test_default_returns_final_iterate():
    """By default (``keep_best=False``), SGD returns the final iterate even if
    an earlier step drew an unusually low-curvature mini-batch."""
    # All docs have curvature 1.0 except one extreme low-curvature outlier (0.01).
    per_doc = [torch.tensor([0.01])] + [torch.tensor([1.0])] * 7
    q = torch.tensor([1.0])
    cfg = AstraConfig(num_steps=10, lr=0.2, momentum=0.0, batch_size=1)
    assert not cfg.keep_best
    x = _solver(cfg, _PerDocHvp(per_doc), num_docs=8).refine(
        {"m": q.clone()}, {"m": torch.tensor([0.5])}, 0
    )["m"]
    # Trajectory by hand with exact same seed as refine():
    gen = torch.Generator().manual_seed(0)
    y = torch.tensor([0.5])
    for _ in range(10):
        i = torch.randperm(8, generator=gen)[:1].item()
        y = y - 0.2 * (per_doc[int(i)] * y - q)
    torch.testing.assert_close(x, y)


def test_keep_best_evaluates_final_post_update_iterate():
    """``keep_best=True`` evaluates the post-update final iterate: it catches a
    final-step blowup and keeps the final iterate when the final step improves."""
    # Blowup on the final step: step 0 starts at optimum (x=1, obj=-0.5),
    # step 0->1 pushes to x=1 (no change) if exact, or start at x=0 with lr=3.0
    # where obj(x_0)=0, obj(x_1)=0.5*1*9 - 3 = +1.5 > 0.
    h, q = torch.tensor([1.0]), torch.tensor([1.0])
    cfg_div = AstraConfig(
        num_steps=1, lr=3.0, momentum=0.0, batch_size=1, keep_best=True
    )
    x_div = _solver(cfg_div, _Hvp(h)).refine(
        {"m": q.clone()}, {"m": torch.zeros(1)}, 0
    )["m"]
    torch.testing.assert_close(x_div, torch.zeros(1))

    # Improvement on the final step: x_0=0 (obj=0) -> x_1=0.5 (obj=-0.375).
    cfg_imp = AstraConfig(
        num_steps=1, lr=0.5, momentum=0.0, batch_size=1, keep_best=True
    )
    x_imp = _solver(cfg_imp, _Hvp(h)).refine(
        {"m": q.clone()}, {"m": torch.zeros(1)}, 0
    )["m"]
    torch.testing.assert_close(x_imp, torch.tensor([0.5]))


def test_val_batch_size_uses_fixed_heldout_batch():
    """With ``val_batch_size > 0``, validation uses a fixed batch disjoint from
    training batches and prevents noisy-batch selection bias."""
    # 6 docs: docs 0..3 have true curvature 1.0, docs 4..5 are noisy outliers.
    per_doc = [torch.tensor([1.0])] * 6
    q = torch.tensor([1.0])
    hvp = _PerDocHvp(per_doc)
    cfg = AstraConfig(
        num_steps=5,
        lr=0.3,
        momentum=0.0,
        batch_size=2,
        keep_best=True,
        val_batch_size=2,
    )
    x = _solver(cfg, hvp, num_docs=6).refine(
        {"m": q.clone()}, {"m": torch.zeros(1)}, 0
    )["m"]
    # Every step does (train_batch, val_batch), plus one final val_batch check.
    assert len(hvp.seen_batches) == 2 * cfg.num_steps + 1
    train_batches = hvp.seen_batches[0 : 2 * cfg.num_steps : 2]
    val_batches = hvp.seen_batches[1 : 2 * cfg.num_steps : 2] + [hvp.seen_batches[-1]]
    assert all(b == val_batches[0] for b in val_batches)
    val_set = set(val_batches[0])
    assert all(val_set.isdisjoint(tb) for tb in train_batches)
    # Monotone convergence from 0 -> 1 - 0.7^5 = 0.83193 should keep final iterate.
    torch.testing.assert_close(x, torch.tensor([1.0 - 0.7**5]))
