"""FOOF preconditions a module's gradient G as G (A + λI)^-1, with A the mean
activation covariance and λ the damping times A's mean eigenvalue."""

import pytest
import torch
from datasets import Dataset

from bergson.config import HessianConfig, IndexConfig, InversionConfig
from bergson.hessians.hessian_approximations import (
    approximate_hessians,
    collect_hessians,
    fit_factored_hessians,
)
from bergson.hessians.preconditioner import FactoredPreconditioner
from bergson.utils.utils import get_device
from tests.ekfac_tests.test_utils import load_sharded_covariances

DOCS = [[1, 2, 3, 4, 5], [6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16, 17, 18]]


def _fit(model, run_path, method, do_eigendecomposition=False):
    ds = Dataset.from_dict({"input_ids": DOCS, "length": [len(d) for d in DOCS]})
    index_cfg = IndexConfig(run_path=str(run_path), include_bias=False)
    index_cfg.partial_run_path.mkdir(parents=True, exist_ok=True)
    target_modules = {
        name
        for name, module in model.base_model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    kwargs = dict(
        model=model,
        data=ds,
        index_cfg=index_cfg,
        hessian_cfg=HessianConfig(method=method),
        target_modules=target_modules,
        batches=[[i] for i in range(len(DOCS))],
    )
    if do_eigendecomposition:
        fit_factored_hessians(
            **kwargs,
            attention_cfgs={},
            path=str(index_cfg.partial_run_path),
            do_eigendecomposition=True,
        )
    else:
        collect_hessians(**kwargs)
    return index_cfg.partial_run_path


def test_foof_activation_covariances_match_kfac(tmp_path, model):
    model = model.to(get_device(0))
    foof = _fit(model, tmp_path / "foof", "foof")
    kfac = _fit(model, tmp_path / "kfac", "kfac")

    expected = load_sharded_covariances(kfac / "activation_sharded")
    got = load_sharded_covariances(foof / "activation_sharded")
    assert got.keys() == expected.keys()
    torch.testing.assert_close(got, expected)

    # One position per token after the first, as the activations are collected.
    num_positions = sum(len(d) - 1 for d in DOCS)
    for name, cov in load_sharded_covariances(foof / "gradient_sharded").items():
        eye = torch.eye(cov.shape[0], dtype=cov.dtype)
        torch.testing.assert_close(cov, num_positions * eye, msg=name)


def test_foof_preconditions_with_the_damped_activation_inverse(tmp_path, model):
    model = model.to(get_device(0))
    path = _fit(model, tmp_path, "foof", do_eigendecomposition=True)
    activations = load_sharded_covariances(path / "activation_sharded")
    num_positions = sum(len(d) - 1 for d in DOCS)

    damping = 0.1
    preconditioner = FactoredPreconditioner.from_path(
        path,
        inversion_cfg=InversionConfig(
            inversion="damped_inverse", damping_factor=damping
        ),
    )
    torch.manual_seed(0)
    grads, expected = {}, {}
    for name, cov in activations.items():
        out_dim = preconditioner.eigen_g[name].shape[0]
        g = torch.randn(2, out_dim, cov.shape[0], dtype=torch.float64)
        a = cov.double() / num_positions
        lam = damping * torch.linalg.eigvalsh(a).mean()
        expected[name] = g @ torch.linalg.inv(a + lam * torch.eye(a.shape[0]))
        grads[name] = g.flatten(1).float()

    got = preconditioner.apply(grads)
    for name in grads:
        g = got[name].double().view_as(expected[name])
        # The eigenvalues carry an overall scale that does not depend on the
        # module, so compare up to one constant.
        scale = (g * expected[name]).sum() / (g * g).sum()
        torch.testing.assert_close(scale * g, expected[name], rtol=1e-4, atol=1e-6)


def test_foof_rejects_ev_correction(tmp_path):
    index_cfg = IndexConfig(run_path=str(tmp_path))
    hessian_cfg = HessianConfig(method="foof", ev_correction=True)
    with pytest.raises(ValueError, match="ev_correction=False"):
        approximate_hessians(index_cfg, hessian_cfg)
