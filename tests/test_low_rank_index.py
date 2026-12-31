"""Compare saved query factors with solving dense queries at score time."""

import pytest
import torch

from bergson.collector.low_rank import LowRankQueryCollector
from bergson.config import PreprocessConfig, ScoreConfig
from bergson.hessians.preconditioner import FactoredPreconditioner
from bergson.moe import expand_moe
from bergson.score.low_rank_index import LowRankQueryIndex
from bergson.score.score import create_scorer

from .test_moe import LIST_PATTERN, backward_pass, build_list_model, make_collector
from .test_score import _write_factored_hessian


def test_solve_during_expert_backward(tmp_path, dataset, monkeypatch):
    model = build_list_model()
    expand_moe(model, LIST_PATTERN)
    plain = make_collector(model)
    shapes = plain.shapes()
    fit = tmp_path / "fit"
    _write_factored_hessian(fit, dict(shapes), num_shards=2)
    inverse = FactoredPreconditioner.from_path(fit, ev_correction=True)
    cfg = plain.cfg
    cfg.run_path = str(tmp_path / "query")
    collector = LowRankQueryCollector(
        model=model,
        data=dataset,
        cfg=cfg,
        preprocess_cfg=PreprocessConfig(hessian_path=str(fit), ev_correction=True),
        query_rank=3,
        full_svd=True,
        query_dtype=torch.bfloat16,
    )
    # The writer must place queries in dataset order, even across batches.
    expected = {}
    for row in [1, 0]:
        x = torch.tensor([dataset[row]["input_ids"]])
        with plain:
            backward_pass(model, x)
        expected[row] = inverse.apply(plain.mod_grads)
        plain.mod_grads.clear()
        with collector:
            backward_pass(model, x)
        collector.process_batch([row], losses=torch.zeros(1))
        assert not collector.mod_grads
    collector.teardown()
    path = cfg.partial_run_path
    assert not (path / "gradients.bin").exists()
    assert (path / "query_factors.bin").stat().st_size == 2 * 2 * 3 * sum(
        o + i for o, i in shapes.values()
    )

    def fail(*args, **kwargs):
        pytest.fail("Scoring tried to solve or decompose saved factors again")

    monkeypatch.setattr("bergson.score.score.load_preconditioner", fail)
    monkeypatch.setattr("bergson.score.score.low_rank_query", fail)
    scorer = create_scorer(
        tmp_path / "scores",
        dataset,
        ScoreConfig(query_path=str(path)),
        PreprocessConfig(),
        torch.device("cpu"),
        torch.float32,
    )
    assert set(scorer.query_low_rank) == set(shapes)
    for m, (o, i) in shapes.items():
        left, right = scorer.query_low_rank[m]
        for row in range(2):
            g = expected[row][m].view(o, i)
            u, s, v = torch.linalg.svd(g, full_matrices=False)
            target = (u[:, :3] * s[:3]) @ v[:3]
            torch.testing.assert_close(
                left[row] @ right[row],
                target,
                rtol=0.01,
                atol=0.003 * g.norm().item() + 1e-6,
            )


def test_load_query_slice_and_dense_exceptions(tmp_path, dataset):
    path = tmp_path / "query"
    index = LowRankQueryIndex.create(
        path, {"a": (7, 5), "b": (2, 4)}, 3, 2, torch.float32, False
    )
    left, right = torch.randn(3, 7, 2), torch.randn(3, 2, 5)
    dense = torch.randn(3, 8)
    index.write([0, 1, 2], {"a": (left.mT, right), "b": (dense,)})
    index.buffer.flush()
    cfg = ScoreConfig(query_path=str(path))

    def load(preprocess=PreprocessConfig()):
        return create_scorer(
            tmp_path / "scores",
            dataset,
            cfg,
            preprocess,
            torch.device("cpu"),
            torch.float32,
            query_range=(1, 3),
            num_queries_total=3,
        )

    scorer = load()
    assert scorer.query_offset == 1
    assert scorer.writer.num_scores == 3
    grads = {"a": torch.randn(2, 35), "b": torch.randn(2, 8)}
    expected = grads["a"] @ (left @ right).flatten(1).T + grads["b"] @ dense.T
    torch.testing.assert_close(scorer.score(grads), expected[:, 1:])
    with pytest.raises(ValueError, match="preconditioned"):
        load(PreprocessConfig(hessian_path="second"))
    cfg.query_rank = 4
    with pytest.raises(ValueError, match="query_rank"):
        load()
    cfg.query_rank = None
    (path / "query_factors.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="Wrong size"):
        load()
