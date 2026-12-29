import pytest
import torch
from torch import nn

from bergson.utils.utils import get_gradient_dtype


def test_get_gradient_dtype_single_dtype():
    model = nn.Linear(4, 4, dtype=torch.bfloat16)
    assert get_gradient_dtype(model) is torch.bfloat16


@pytest.mark.parametrize(
    ("dtypes", "expected"),
    [
        ((torch.bfloat16, torch.float32), torch.float32),
        ((torch.float16, torch.float64), torch.float64),
        ((torch.bfloat16, torch.float16), torch.float16),
        ((torch.bfloat16, torch.float16, torch.float32), torch.float32),
    ],
)
def test_get_gradient_dtype_multiple_dtypes_uses_priority(dtypes, expected):
    model = nn.Module()
    for i, dtype in enumerate(dtypes):
        setattr(model, f"p{i}", nn.Parameter(torch.randn(2, 2, dtype=dtype)))

    assert get_gradient_dtype(model) is expected


def test_get_gradient_dtype_ignores_frozen_parameters():
    model = nn.Module()
    model.frozen = nn.Parameter(
        torch.randn(2, 2, dtype=torch.float64), requires_grad=False
    )
    model.trainable = nn.Parameter(
        torch.randn(2, 2, dtype=torch.bfloat16), requires_grad=True
    )

    assert get_gradient_dtype(model) is torch.bfloat16
