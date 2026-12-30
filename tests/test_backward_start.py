"""The backward pass starts at the first module a collector gathers."""

from pathlib import Path

import pytest
import torch
from datasets import Dataset

from bergson.config import HessianConfig, IndexConfig
from bergson.hessians.hessian_approximations import fit_factored_hessians
from bergson.hessians.kfac import CovarianceCollector
from bergson.utils.utils import get_layer_list
from tests.ekfac_tests.test_module_ownership import full_matrices
from tests.test_grad_checkpointing import BATCHES, network


@pytest.mark.parametrize("checkpointing", [False, True])
def test_fit_of_the_last_layer_stops_the_backward_there(
    tmp_path: Path, checkpointing: bool
):
    """Fitting only the last layer never runs the backward pass through the
    first, and gathers what a backward pass through the whole model does."""
    ids = [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13], [14, 15, 16, 17, 18, 19]]
    data = Dataset.from_dict({"input_ids": ids, "length": [len(x) for x in ids]})

    reached = {}
    for whole in (False, True):
        model = network("mixtral")
        # Gradients for the embeddings take the backward pass all the way back
        model.get_input_embeddings().requires_grad_(whole)
        layers = get_layer_list(model)
        collector = CovarianceCollector(
            model=model.base_model, path=str(tmp_path / "names"), dtype=torch.float64
        )
        last = f"layers.{len(layers) - 1}."
        targets = {name for name in collector.target_info if name.startswith(last)}
        assert targets

        calls = []
        layers[0].register_full_backward_hook(lambda *_: calls.append(1))
        cfg = IndexConfig(
            run_path=str(tmp_path / str(whole)), grad_checkpointing=checkpointing
        )
        cfg.partial_run_path.mkdir(parents=True)
        torch.manual_seed(0)
        fit_factored_hessians(
            model,
            data,
            cfg,
            HessianConfig(method="kfac", ev_correction=True, hessian_dtype="fp64"),
            target_modules=targets,
            attention_cfgs={},
            batches=BATCHES,
            path=str(cfg.partial_run_path),
            do_eigendecomposition=True,
        )
        reached[whole] = bool(calls)

    assert reached == {False: False, True: True}
    for sub in (
        "activation_sharded",
        "gradient_sharded",
        "eigenvalue_correction_sharded",
    ):
        expected = full_matrices(str(tmp_path / "True.part" / sub), 1)
        actual = full_matrices(str(tmp_path / "False.part" / sub), 1)
        assert expected.keys() == actual.keys() and expected
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name])


def test_modules_sharing_an_input_still_share_it(tmp_path: Path):
    """The query, key and value projections of the first collected layer take one
    input, which a fit sums once for all three."""
    aliases = {}
    for whole in (False, True):
        model = network("mixtral")
        model.get_input_embeddings().requires_grad_(whole)
        collector = CovarianceCollector(
            model=model.base_model, path=str(tmp_path / str(whole)), dtype=torch.float64
        )
        x = torch.randint(0, 64, (2, 6), device=model.device)
        with collector.with_batch(torch.ones_like(x, dtype=torch.bool)):
            model.base_model(x).last_hidden_state.sum().backward()
        aliases[whole] = dict(collector.aliases)

    assert aliases[False] == aliases[True]
    assert "layers.0.self_attn.k_proj" in aliases[False]
