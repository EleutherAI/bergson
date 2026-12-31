"""Rotating every document's gradient at once gives each one's rotation."""

import pytest
import torch

from bergson.gradients import OuterProductGradients, rotate_documents
from bergson.hessians.preconditioner import FactoredPreconditioner


def test_rotate_documents_matches_each_document():
    generator = torch.Generator().manual_seed(0)
    for n, o, i in [(1, 3, 5), (4, 7, 2), (3, 6, 6)]:
        grads = torch.randn(n, o, i, generator=generator, dtype=torch.float64)
        eigen_g = torch.linalg.qr(
            torch.randn(o, o, generator=generator, dtype=torch.float64)
        )[0]
        eigen_a = torch.linalg.qr(
            torch.randn(i, i, generator=generator, dtype=torch.float64)
        )[0]
        expected = torch.stack([eigen_g.mT @ g @ eigen_a for g in grads])
        torch.testing.assert_close(rotate_documents(grads, eigen_g, eigen_a), expected)


# One row per gradient, then fewer rows than both widths, between them, and more
@pytest.mark.parametrize("rows", [None, 2, 6, 12])
@pytest.mark.parametrize("adam", [False, True])
def test_preconditioned_rows_match_formed_gradients(rows, adam):
    torch.manual_seed(0)
    leading = (3,) if rows is None else (3, rows)
    grads = OuterProductGradients(
        g=torch.randn(*leading, 4),
        a=torch.cat([torch.randn(*leading, 8), torch.zeros(*leading, 1)], -1),
        bias=torch.randn(3, 4),
        bias_col=torch.eye(9)[8],
        divisor=torch.rand(4, 9) + 0.5 if adam else None,
    )
    eigen_a, eigen_g = (torch.linalg.qr(torch.randn(d, d))[0] for d in (9, 4))
    preconditioner = FactoredPreconditioner(
        {"m": eigen_a}, {"m": eigen_g}, {"m": torch.rand(4, 9)}, power=-0.5
    )
    formed = {"m": grads.materialize().flatten(1)}
    expected = preconditioner.apply(formed, rotate_back=False)["m"]
    actual = preconditioner.apply({"m": grads}, rotate_back=False)["m"]
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
