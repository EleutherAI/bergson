"""The corrections don't depend on whether the rows or the documents' gradients
are rotated, which the collector chooses by the length of the documents."""

import pytest
import torch
import torch.nn as nn

from bergson.gradients import GradientProcessor
from bergson.hessians.eigenvectors import LambdaCollector
from bergson.utils.utils import get_device


# Shorter than both of the module's widths, between them, and longer than both
@pytest.mark.parametrize("seq_len", [2, 6, 12])
@pytest.mark.parametrize("in_dim, out_dim", [(4, 9), (9, 4)])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("local_bytes", [0, float("inf")])
def test_corrections_match_rotated_document_gradients(
    tmp_path, seq_len, in_dim, out_dim, bias, local_bytes
):
    torch.manual_seed(0)
    device = get_device(0)
    model = nn.Sequential(nn.Linear(in_dim, out_dim)).double().to(device)
    eigen_a, eigen_g = (
        torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))[0].to(device)
        for d in (in_dim + bias, out_dim)
    )
    collector = LambdaCollector(
        model=model,
        path=str(tmp_path),
        dtype=torch.float64,
        processor=GradientProcessor(include_bias=bias),
        eigenvectors=({"0": eigen_a}, {"0": eigen_g}),
        local_bytes=local_bytes,
    )

    expected = torch.zeros(out_dim, in_dim + bias, dtype=torch.float64, device=device)
    for _ in range(2):
        x = torch.randn(
            3, seq_len, in_dim, dtype=torch.float64, device=device, requires_grad=True
        )
        with collector.with_batch(torch.ones(3, seq_len, dtype=torch.bool)):
            (model(x) ** 3).sum().backward()

        for document in x.detach():
            loss = (model(document) ** 3).sum()
            weight, bias_grad = torch.autograd.grad(loss, list(model.parameters()))
            grad = weight
            if bias:
                grad = torch.cat([weight, bias_grad.unsqueeze(1)], dim=1)
            expected += (eigen_g.mT @ grad @ eigen_a) ** 2

    actual = collector.eigenvalue_corrections["0"].to(device)
    torch.testing.assert_close(actual, expected)
