from pathlib import Path

import pytest
import torch

from bergson import (
    CollectorComputer,
    GradientProcessor,
    IndexConfig,
    InMemoryCollector,
    PreprocessConfig,
    collect_gradients,
)
from bergson.builder import Builder
from bergson.data import load_gradient_dataset
from bergson.hessians.autocorrelation import AutocorrelationCollector

from .multi_gpu import requires_gpus
from .warm_workers import run_bergson


@requires_gpus(1)
def test_reduce_cli(tmp_path: Path):
    result = run_bergson(
        "reduce",
        "test_reduce_e2e",
        "--model",
        "EleutherAI/pythia-14m",
        "--dataset",
        "NeelNanda/pile-10k",
        "--split",
        "train[:100]",
        "--truncation",
        "--aggregation",
        "mean",
        "--unit_normalize",
        "--token_batch_size",
        "1024",
        "--nproc_per_node",
        str(min(2, torch.cuda.device_count())),
        cwd=tmp_path,
    )

    assert (
        "error" not in result.stderr.lower()
    ), f"Error found in stderr: {result.stderr}"

    # Load the gradient index
    index_cfg = IndexConfig(run_path=str(tmp_path / "test_reduce_e2e"))
    ds = load_gradient_dataset(Path(index_cfg.run_path))
    assert len(ds) == 1

    grads = torch.tensor(ds["gradients"][:])
    assert not torch.isnan(grads).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_reduce_with_preconditioning(tmp_path: Path, model, dataset):
    # Step 1: fit an autocorrelation Hessian on the data
    fit_cfg = IndexConfig(run_path=str(tmp_path / "hessian"), token_batch_size=1024)
    fit_cfg.partial_run_path.mkdir(parents=True, exist_ok=True)

    hess_collector = AutocorrelationCollector(
        model=model.base_model,
        data=dataset,
        path=str(fit_cfg.partial_run_path),
        processor=GradientProcessor(),
        attention_cfgs={},
    )
    CollectorComputer(
        model=model,
        data=dataset,
        collector=hess_collector,
        cfg=fit_cfg,
    ).run_with_collector_hooks(desc="Fit autocorrelation Hessian")

    # Step 2: reduce with preconditioning pointing at the fitted Hessian
    preprocess_cfg = PreprocessConfig(
        aggregation="mean", hessian_path=str(fit_cfg.partial_run_path)
    )
    reduce_index_cfg = IndexConfig(
        run_path=str(tmp_path / "reduce_hess"),
        token_batch_size=1024,
    )

    collect_gradients(
        model=model,
        data=dataset,
        processor=GradientProcessor(),
        cfg=reduce_index_cfg,
        preprocess_cfg=preprocess_cfg,
    )

    ds_out = load_gradient_dataset(reduce_index_cfg.partial_run_path)
    assert len(ds_out) == 1
    grads = torch.tensor(ds_out["gradients"][:])
    assert not torch.isnan(grads).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_in_memory_reduce(tmp_path: Path, model, dataset):
    model.cuda()
    cfg = IndexConfig(
        run_path=str(tmp_path / "reduction"),
        token_batch_size=1024,
    )
    cfg.partial_run_path.mkdir(parents=True, exist_ok=True)

    preprocess_cfg = PreprocessConfig(
        aggregation="mean",
    )

    collector = InMemoryCollector(
        model=model.base_model,
        cfg=cfg,
        processor=GradientProcessor(),
        data=dataset,
        preprocess_cfg=preprocess_cfg,
        attention_cfgs={},
    )

    CollectorComputer(
        model=model,
        data=dataset,
        collector=collector,
        cfg=cfg,
    ).run_with_collector_hooks(desc="In-memory reduce")

    assert all(len(collector.gradients[name]) == 1 for name in collector.gradients)


@pytest.mark.parametrize("unit_normalize", [False, True])
def test_aggregate_matches_per_example_gradients(
    tmp_path: Path, model, dataset, unit_normalize: bool, monkeypatch
):
    """The mean query equals the mean of the per-example gradients, whether each
    module is added as its gradients arrive or after the whole gradient, which
    unit normalization needs."""
    streamed = []
    accumulate = Builder.accumulate

    def spy(self, name, g):
        streamed.append(name)
        accumulate(self, name, g)

    monkeypatch.setattr(Builder, "accumulate", spy)

    def collect(name: str, aggregation: str) -> torch.Tensor:
        cfg = IndexConfig(run_path=str(tmp_path / name), token_batch_size=1024)
        collect_gradients(
            model=model,
            data=dataset,
            processor=GradientProcessor(),
            cfg=cfg,
            preprocess_cfg=PreprocessConfig(
                aggregation=aggregation, unit_normalize=unit_normalize
            ),
        )
        ds = load_gradient_dataset(cfg.partial_run_path)
        return torch.tensor(ds["gradients"][:])

    rows = collect("rows", "none")
    mean = collect("mean", "mean")
    torch.testing.assert_close(mean[0], rows.mean(dim=0))
    assert bool(streamed) != unit_normalize
