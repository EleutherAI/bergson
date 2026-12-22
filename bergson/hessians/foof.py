from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor

from bergson.hessians.kfac import CovarianceCollector


@dataclass(kw_only=True)
class FoofCollector(CovarianceCollector):
    """
    Collects the activation covariances for FOOF (Benzing, 2022,
    https://arxiv.org/abs/2201.12250).

    FOOF is K-FAC with the gradient covariance replaced by the identity, so a
    module's preconditioned gradient is ``G (A + λI)^-1``. Fitting needs forward
    passes only. The gradient covariance is saved as ``num_positions`` times the
    identity, so the eigendecomposition gives it unit eigenvalues and the rest
    of the K-FAC pipeline applies unchanged.
    """

    def backward_hook(self, module: nn.Module, g: Tensor) -> None:
        """No gradient covariance is collected."""

    def teardown(self) -> None:
        """Set each gradient covariance to the identity times the positions its
        activation covariance summed, then save both."""
        counts = dict(self.num_positions)
        if dist.is_initialized():
            totals = torch.tensor(
                list(counts.values()), device=self.shard_computer.device
            )
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            counts = dict(zip(counts, totals.tolist()))

        for name, cov in self.S_cov_dict.items():
            cov.zero_().diagonal().fill_(counts[name])

        super().teardown()
