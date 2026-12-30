"""CovarianceCollector refuses saved sums that belong to another fit."""

import pytest
import torch
import torch.nn as nn

from bergson.gradients import GradientProcessor
from bergson.hessians.kfac import CovarianceCollector
from bergson.utils.utils import get_device


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 6, bias=False)

    def forward(self, x):
        return self.lin(x)


def _collector(model, tmp_path):
    return CovarianceCollector(
        model=model,
        dtype=torch.float64,
        path=str(tmp_path),
        processor=GradientProcessor(),
    )


def test_load_rejects_other_modules(tmp_path):
    model = TinyModel().to(get_device(0))
    collector = _collector(model, tmp_path)
    state = collector.state_dict()
    state["A_cov"] = {"other": state["A_cov"]["lin"]}

    with pytest.raises(ValueError, match="A_cov"):
        collector.load_state_dict(state)


def test_load_rejects_other_shapes(tmp_path):
    model = TinyModel().to(get_device(0))
    collector = _collector(model, tmp_path)
    state = collector.state_dict()
    # One row of the sum broadcasts into the full matrix, so check shapes.
    state["S_cov"] = {"lin": state["S_cov"]["lin"][:1].clone()}

    with pytest.raises(ValueError, match="shape"):
        collector.load_state_dict(state)
