"""The marks of a test whose ranks each need a GPU of their own."""

import pytest
import torch


def requires_gpus(count: int):
    """Skip a test without ``count`` GPUs, and run all such tests on one xdist
    worker. NCCL ranks wait by spinning on their GPU, so two of these tests at
    once each hold a GPU the other is waiting for, and both take many times as
    long."""
    skip = pytest.mark.skipif(
        torch.cuda.device_count() < count, reason=f"Requires {count} GPUs"
    )
    return lambda test: skip(pytest.mark.xdist_group("multi_gpu")(test))
