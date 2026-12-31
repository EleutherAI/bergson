import os
import shutil

import pytest
import torch
from datasets import Dataset

import bergson.hessians.hessian_approximations as fit
from bergson.config import (
    DataConfig,
    DistributedConfig,
    HessianConfig,
    HessianPipelineConfig,
    IndexConfig,
    PreprocessConfig,
    QuerySetConfig,
    ScoreConfig,
)
from bergson.data import load_scores
from bergson.hessians.pipeline import hessian_pipeline


def test_hessian_pipeline_rejects_unit_normalize(tmp_path):
    """Cosine similarity (unit_normalize) is not supported with the
    Kronecker-factored Hessians hessian_pipeline fits and applies."""
    with pytest.raises(ValueError, match="unit_normalize"):
        hessian_pipeline(
            IndexConfig(run_path=str(tmp_path / "run")),
            HessianConfig(method="kfac"),
            ScoreConfig(),
            PreprocessConfig(unit_normalize=True),
            HessianPipelineConfig(),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_hessian_pipeline_resume_reruns_interrupted_steps(tmp_path):
    """A fit or apply that died mid-way leaves only its ``.part`` output, and a
    resumed run must redo it rather than skip it."""
    run = tmp_path / "run"

    def run_pipeline():
        hessian_pipeline(
            IndexConfig(
                run_path=str(run),
                model="EleutherAI/pythia-14m",
                data=DataConfig(
                    dataset="NeelNanda/pile-10k", split="train[:8]", truncation=True
                ),
                token_batch_size=512,
                precision="fp32",
                filter_modules="embed_out",
                distributed=DistributedConfig(nproc_per_node=1),
            ),
            HessianConfig(method="kfac", ev_correction=True, use_dataset_labels=True),
            ScoreConfig(batch_size=64),
            PreprocessConfig(),
            HessianPipelineConfig(
                query=QuerySetConfig(
                    dataset="NeelNanda/pile-10k",
                    split="train[8:10]",
                    truncation=True,
                    aggregation="none",
                ),
                resume=True,
            ),
        )

    run_pipeline()
    finished = {p.name for p in run.iterdir()}
    assert {"query", "hessian", "kfac_query", "scores"} <= finished

    # Fake an interrupted fit and apply: only their .part directories remain.
    shutil.move(run / "hessian" / "kfac", run / "hessian" / "kfac.part")
    shutil.move(run / "kfac_query", run / "kfac_query.part")
    shutil.rmtree(run / "scores")
    run_pipeline()
    assert (run / "hessian" / "kfac").exists()
    assert not (run / "hessian" / "kfac.part").exists()
    assert (run / "kfac_query").exists()
    assert not (run / "kfac_query.part").exists()
    assert (run / "scores").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_hessian_pipeline_reruns_over_finished_outputs(tmp_path):
    """Running again into a finished run replaces its outputs."""
    run = tmp_path / "run"

    def run_pipeline():
        hessian_pipeline(
            IndexConfig(
                run_path=str(run),
                model="EleutherAI/pythia-14m",
                data=DataConfig(
                    dataset="NeelNanda/pile-10k", split="train[:8]", truncation=True
                ),
                token_batch_size=512,
                precision="fp32",
                filter_modules="embed_out",
                distributed=DistributedConfig(nproc_per_node=1),
                overwrite=True,
            ),
            HessianConfig(method="kfac", ev_correction=True, use_dataset_labels=True),
            ScoreConfig(batch_size=64),
            PreprocessConfig(),
            HessianPipelineConfig(
                query=QuerySetConfig(
                    dataset="NeelNanda/pile-10k",
                    split="train[8:10]",
                    truncation=True,
                    aggregation="none",
                ),
            ),
        )

    run_pipeline()
    run_pipeline()
    assert (run / "kfac_query" / "info.json").exists()
    assert not (run / "kfac_query" / "kfac_query.part").exists()
    assert not (run / "kfac_query.part").exists()
    assert (run / "scores").exists()


def test_hessian_pipeline_passes_projection_config_to_apply(tmp_path, monkeypatch):
    """The apply step must compress the query with the same projection settings
    as the index it is scored against."""
    captured = []

    def fake_apply(name, fn, args, dist_cfg):
        captured.append(args[0])
        os.makedirs(args[0].run_path)

    for name in [
        "build_query",
        "approximate_hessians",
        "score_dataset",
        "save_run_config",
    ]:
        monkeypatch.setattr(f"bergson.hessians.pipeline.{name}", lambda *a, **kw: None)
    monkeypatch.setattr(
        "bergson.hessians.pipeline.launch_distributed_run",
        fake_apply,
    )

    index_cfg = IndexConfig(
        run_path=str(tmp_path / "run"),
        projection_dim=16,
        projection_type="normal",
        projection_scale="row_norm",
        projection_seed=3,
    )
    hessian_pipeline(
        index_cfg,
        HessianConfig(method="kfac"),
        ScoreConfig(),
        PreprocessConfig(),
        HessianPipelineConfig(),
    )

    (ekfac_cfg,) = captured
    assert ekfac_cfg.projection_dim == 16
    assert ekfac_cfg.projection_type == "normal"
    assert ekfac_cfg.projection_scale == "row_norm"
    assert ekfac_cfg.projection_seed == 3


@pytest.mark.parametrize("limit", [None, 0, 2, 10])
def test_fit_document_limit(tmp_path, monkeypatch, limit):
    """Select before sharding and leave the scored rows in the original order."""
    docs = Dataset.from_dict({"length": [3, 8, 4, 7, 6]})
    monkeypatch.setattr(fit, "setup_data_pipeline", lambda cfg: (docs, len(docs)))
    seen = []

    def launch(name, worker, args, dist):
        seen.append(args[2]["length"][:])

    monkeypatch.setattr(fit, "launch_distributed_run", launch)
    fit.approximate_hessians(
        IndexConfig(run_path=str(tmp_path / "hessian")),
        HessianConfig(method="kfac", ev_correction=True),
        stats_sample_size=limit,
    )
    expected = docs.shuffle(seed=0)["length"][:2] if limit == 2 else docs["length"][:]
    assert seen == [expected]
    assert docs["length"][:] == [3, 8, 4, 7, 6]


@pytest.mark.parametrize("attribute_tokens", [False, True])
def test_low_rank_pipeline(tmp_path, monkeypatch, dataset, attribute_tokens):
    """Compare saved factors with dense queries for document and output token scores."""
    docs = dataset.add_column("length", [5, 5])
    queries = docs.select([1, 0, 1])
    for target, rows in [
        ("bergson.hessians.hessian_approximations", docs),
        ("bergson.build", queries),
        ("bergson.score.score", docs),
    ]:
        monkeypatch.setattr(
            f"{target}.setup_data_pipeline", lambda cfg, rows=rows: (rows, len(rows))
        )

    def run(name, compressed, tokens=False):
        path = tmp_path / name
        hessian_pipeline(
            IndexConfig(
                run_path=str(path),
                model="EleutherAI/tiny-Phi3ForCausalLM-3",
                filter_modules="lm_head",
                attribute_tokens=tokens,
                distributed=DistributedConfig(nproc_per_node=1),
            ),
            HessianConfig(method="kfac", ev_correction=True, use_dataset_labels=True),
            ScoreConfig(query_rank=2, query_full_svd=True, query_batch_size=2),
            PreprocessConfig(),
            HessianPipelineConfig(
                stats_sample_size=1, save_low_rank_queries=compressed
            ),
        )
        scores = load_scores(path / "scores")
        assert scores.is_written() and scores[:].shape == (8 if tokens else 2, 3)
        assert (
            torch.load(
                path / "hessian" / "kfac" / "total_processed.pt",
                map_location="cpu",
                weights_only=True,
            ).item()
            == 4
        )
        return torch.tensor(scores[:])

    dense = run("dense", False)
    scores = run("compressed", True, tokens=attribute_tokens)
    if attribute_tokens:
        # Each five-token document has four next-token losses. Their output
        # influence must sum to its score against each full query document.
        scores = scores.reshape(2, 4, 3).sum(1)
    assert not (tmp_path / "compressed" / "query").exists()
    assert not list((tmp_path / "compressed").rglob("gradients.bin"))
    assert (tmp_path / "compressed" / "kfac_query" / "query_factors.bin").exists()
    torch.testing.assert_close(scores, dense, rtol=1e-4, atol=1e-3)
