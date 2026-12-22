"""An exact FAISS index must score like the Attributor does without FAISS."""

from pathlib import Path

import numpy as np
import pytest
import torch

from bergson import Attributor, FaissConfig, GradientProcessor
from bergson.data import create_index

from .test_faiss_ann_cpu_load import requires_faiss

SIZES = {"module_a": 6, "module_b": 4}
N = 32


def _write_index(root: Path, scale: float = 1.0) -> dict[str, torch.Tensor]:
    """Write random gradients with a zero row, and their second moments as
    the Hessian. Returns the gradients by module."""
    rng = np.random.default_rng(0)
    # Uneven column scales, so that preconditioning changes the ranking.
    data = rng.standard_normal((N, 10)) * np.linspace(0.1, 3.0, 10)
    data[5] = 0.0
    data = data.astype("<f4")
    mm = create_index(root, num_grads=N, grad_sizes=SIZES, dtype=np.float32)
    mm[:] = data
    mm.flush()

    grads = dict(zip(SIZES, torch.from_numpy(data).split(list(SIZES.values()), dim=1)))
    hessians = {name: scale * g.mT @ g / N for name, g in grads.items()}
    GradientProcessor(hessians=hessians).save(root)
    return grads


def _scores(attr: Attributor, query: dict[str, torch.Tensor]) -> torch.Tensor:
    values, indices = attr.search(query, k=N)
    scores = torch.empty(N)
    scores[indices[0]] = values[0].float()
    return scores


@requires_faiss
@pytest.mark.parametrize("unit_norm", [False, True])
def test_faiss_matches_dense_with_hessian(tmp_path: Path, unit_norm: bool):
    grads = _write_index(tmp_path)
    query = {name: g[:1].clone() for name, g in grads.items()}

    dense = _scores(
        Attributor(tmp_path, unit_norm=unit_norm, hessian_path=tmp_path), query
    )
    raw = _scores(Attributor(tmp_path, unit_norm=unit_norm), query)
    with_faiss = _scores(
        Attributor(
            tmp_path,
            unit_norm=unit_norm,
            hessian_path=tmp_path,
            faiss_cfg=FaissConfig(),
        ),
        query,
    )

    # The Hessian changes the scores, so the comparison below means something.
    assert not torch.allclose(dense, raw, rtol=1e-2)
    torch.testing.assert_close(with_faiss, dense, rtol=1e-4, atol=1e-5)
    assert with_faiss[5] == 0.0
    if unit_norm:
        assert with_faiss[0] == pytest.approx(1.0, abs=1e-4)


@requires_faiss
def test_faiss_rejects_index_built_for_another_hessian(tmp_path: Path):
    _write_index(tmp_path / "index")
    _write_index(tmp_path / "other", scale=2.0)
    index = tmp_path / "index"

    Attributor(index, unit_norm=True, hessian_path=index, faiss_cfg=FaissConfig())
    with pytest.raises(ValueError, match="was built with preconditioner"):
        Attributor(
            index,
            unit_norm=True,
            hessian_path=tmp_path / "other",
            faiss_cfg=FaissConfig(),
        )
