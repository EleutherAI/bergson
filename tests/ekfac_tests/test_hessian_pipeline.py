import os
import shutil

import numpy as np
import pytest
import torch

from bergson.config import (
    AstraConfig,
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


def test_unit_normalize_divides_by_self_influences(tmp_path):
    """With the training documents as the queries, the self-influences are the
    diagonal of the unnormalized scores."""
    data: dict = dict(dataset="NeelNanda/pile-10k", split="train[:6]", truncation=True)
    scores = {}
    for normalize in (False, True):
        hessian_pipeline(
            IndexConfig(
                run_path=str(tmp_path / str(normalize)),
                model="EleutherAI/tiny-GPTNeoXForCausalLM",
                data=DataConfig(**data),
                token_batch_size=512,
                precision="fp32",
                filter_modules="embed_out",
                distributed=DistributedConfig(nproc_per_node=1),
            ),
            HessianConfig(method="kfac", ev_correction=True, use_dataset_labels=True),
            ScoreConfig(batch_size=64),
            PreprocessConfig(unit_normalize=normalize),
            HessianPipelineConfig(query=QuerySetConfig(**data, aggregation="none")),
        )
        scores[normalize] = load_scores(tmp_path / str(normalize) / "scores")[:]

    self_influence = np.diag(scores[False])
    expected = scores[False] / np.sqrt(np.outer(self_influence, self_influence))
    np.testing.assert_allclose(scores[True], expected, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize(
    "index, pipeline",
    [
        (dict(projection_dim=16), HessianPipelineConfig()),
        (dict(), HessianPipelineConfig(astra=AstraConfig(num_steps=1))),
    ],
    ids=["projection", "astra"],
)
def test_unit_normalize_is_rejected(tmp_path, index, pipeline):
    with pytest.raises(ValueError, match="unit_normalize"):
        hessian_pipeline(
            IndexConfig(run_path=str(tmp_path / "run"), **index),
            HessianConfig(method="kfac"),
            ScoreConfig(),
            PreprocessConfig(unit_normalize=True),
            pipeline,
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
