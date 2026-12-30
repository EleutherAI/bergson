import pytest
import torch

from bergson.process_grads import normalize_and_aggregate_grads


@pytest.mark.parametrize("aggregation", ["none", "mean"])
def test_unit_normalize_keeps_zero_query_gradient_zero(aggregation):
    """A zero query gradient stays zero when unit normalized, as in the Builder."""
    torch.manual_seed(0)
    grads = {"a": torch.randn(3, 10), "b": torch.randn(3, 6)}
    # A document under 2 tokens is skipped, which leaves its index row at zero.
    for g in grads.values():
        g[1] = 0.0

    out = normalize_and_aggregate_grads(
        grads,
        list(grads),
        unit_normalize=True,
        device=torch.device("cpu"),
        aggregate_grads=aggregation,
    )

    flat = torch.cat(list(grads.values()), dim=1)
    expected = flat / flat.norm(dim=1, keepdim=True)
    expected[1] = 0.0
    if aggregation == "mean":
        expected = expected.mean(0, keepdim=True)
    torch.testing.assert_close(torch.cat([out[m] for m in grads], dim=1), expected)
