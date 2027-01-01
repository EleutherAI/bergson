from pathlib import Path

import pytest
import torch

from bergson import GradientProcessor
from bergson.config import HessianConfig, IndexConfig
from bergson.hessians import hessian_approximations as ha
from bergson.hessians.hessian_approximations import approximate_hessians

from .warm_workers import run_bergson


def test_ekfac_rejects_nonzero_projection_dim(tmp_path: Path):
    """EK-FAC fitting doesn't support gradient projection, so a nonzero
    projection_dim must fail fast."""
    index_cfg = IndexConfig(run_path=str(tmp_path), projection_dim=16)
    hessian_cfg = HessianConfig(method="kfac", ev_correction=True)

    with pytest.raises(ValueError, match="projection_dim=0"):
        approximate_hessians(index_cfg, hessian_cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_autocorrelation_hessian_e2e(tmp_path: Path):
    result = run_bergson(
        "hessian",
        "test_e2e",
        "--model",
        "EleutherAI/pythia-14m",
        "--dataset",
        "NeelNanda/pile-10k",
        "--split",
        "train[:16]",
        "--truncation",
        "--projection_dim",
        "4",
        "--token_batch_size",
        "1024",
        "--precision",
        "bf16",
        "--method",
        "autocorrelation",
        "--nproc_per_node",
        "1",
        cwd=tmp_path,
    )

    assert "Error" not in result.stderr, f"Error found in stderr:\n{result.stderr}"

    processor = GradientProcessor.load(tmp_path / "test_e2e")

    assert processor.hessians is not None
    assert processor.hessians_eigen is not None

    assert len(processor.hessians) > 0
    assert len(processor.hessians_eigen) > 0


def test_fit_respects_document_cap(tmp_path, monkeypatch):
    cfg = IndexConfig(run_path=str(tmp_path), token_batch_size=128, max_batch_size=2)
    hessian = HessianConfig(method="kfac")
    monkeypatch.setattr(ha, "init_dist", lambda *args: None)
    monkeypatch.setattr(ha, "setup_model_and_peft", lambda *args, **kw: (None, None))
    batches = []
    monkeypatch.setattr(
        ha, "fit_factored_hessians", lambda **kw: batches.extend(kw["batches"])
    )
    ha.hessian_worker(0, 0, 1, cfg, hessian, {"length": [4, 6, 5, 2, 3]})
    assert sorted(map(len, batches)) == [1, 2, 2]
    assert sorted(i for batch in batches for i in batch) == list(range(5))


def test_negative_gather_budget():
    with pytest.raises(ValueError, match="max_gather_bytes"):
        HessianConfig(method="kfac", max_gather_bytes=-1)
