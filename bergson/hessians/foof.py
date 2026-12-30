from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor

from bergson.hessians.kfac import CovarianceCollector


@dataclass(kw_only=True)
class FoofCollector(CovarianceCollector):
    """
    Collects activation covariances for FOOF (https://arxiv.org/abs/2201.12250):
    K-FAC with an identity gradient covariance.
    """

    def batch_experts(self) -> set[str]:
        # Batched experts are summed in the backward pass, which FOOF doesn't run.
        return set()

    def backward_hook(self, module: nn.Module, g: Tensor) -> None:
        pass

    def teardown(self) -> None:
        """Save the gradient covariance as ``num_positions * I``."""
        counts = dict(self.num_positions)
        if dist.is_initialized():
            totals = torch.tensor(
                list(counts.values()), device=self.shard_computer.device
            )
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            counts = dict(zip(counts, totals.tolist()))
        # A module that took an earlier module's input is counted at teardown.
        for name, earlier in self.aliases.items():
            counts[name] = counts[earlier]

        for name, cov in self.S_cov_dict.items():
            cov.zero_().diagonal().fill_(counts[name])

        super().teardown()
