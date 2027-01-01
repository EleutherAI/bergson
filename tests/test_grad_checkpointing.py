"""Rerunning layers in the backward pass must not change what collectors gather."""

from pathlib import Path
from typing import Any

import pytest
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, NemotronHConfig, PreTrainedModel

from bergson import GradientProcessor, collect_gradients
from bergson.collector.grad_checkpointing import grad_checkpointing
from bergson.config import HessianConfig, IndexConfig
from bergson.data import load_module_gradients
from bergson.hessians.hessian_approximations import fit_factored_hessians
from bergson.hessians.kfac import CovarianceCollector
from bergson.moe import expand_moe
from bergson.utils.utils import get_device, get_layer_list
from tests.ekfac_tests.test_module_ownership import full_matrices
from tests.test_moe import PATTERN, build_model

FAMILIES = ["gpt_oss", "mixtral", "nemotron_h"]
BATCHES = [[0, 1], [2]]
# Nemotron-H's grouped convolution can't be collected
FILTER = "*.conv1d"


def nemotron_h_config() -> NemotronHConfig:
    return NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        layers_block_type=["mamba", "moe", "attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16,
        moe_latent_size=8,
        ssm_state_size=8,
        mamba_num_heads=8,
        mamba_head_dim=8,
        n_groups=1,
        use_mamba_kernels=False,
    )


def network(family: str) -> PreTrainedModel:
    model: Any
    if family == "nemotron_h":
        torch.manual_seed(0)
        config = nemotron_h_config()
        model = AutoModelForCausalLM.from_config(config).eval()
        expand_moe(model, "model.layers.1.mixer.experts")
    else:
        model = build_model(family)
        expand_moe(model, PATTERN)
    model.requires_grad_(False)
    return model.double().to(get_device(0))


@pytest.fixture
def data() -> Dataset:
    ids = [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13], [14, 15, 16, 17, 18, 19]]
    return Dataset.from_dict({"input_ids": ids, "length": [len(x) for x in ids]})


@pytest.mark.parametrize("family", FAMILIES)
def test_ekfac_fit(tmp_path: Path, data, family: str):
    for checkpointing in (False, True):
        cfg = IndexConfig(
            run_path=str(tmp_path / str(checkpointing)),
            filter_modules=FILTER,
            grad_checkpointing=checkpointing,
        )
        cfg.partial_run_path.mkdir(parents=True)
        torch.manual_seed(0)
        fit_factored_hessians(
            network(family),
            data,
            cfg,
            # Sampled labels would put the corrections partly along eigenvectors of
            # zero eigenvalues, which rounding alone changes
            HessianConfig(
                method="kfac",
                ev_correction=True,
                hessian_dtype="fp64",
                use_dataset_labels=True,
            ),
            target_modules=None,
            attention_cfgs={},
            batches=BATCHES,
            path=str(cfg.partial_run_path),
            do_eigendecomposition=True,
        )

    for sub in (
        "activation_sharded",
        "gradient_sharded",
        "eigenvalue_correction_sharded",
    ):
        expected = full_matrices(str(tmp_path / "False.part" / sub), 1)
        actual = full_matrices(str(tmp_path / "True.part" / sub), 1)
        assert expected.keys() == actual.keys()
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name])


@pytest.mark.parametrize("family", FAMILIES)
def test_gradient_collection(tmp_path: Path, data, family: str):
    grads = {}
    for checkpointing in (False, True):
        cfg = IndexConfig(
            run_path=str(tmp_path / str(checkpointing)),
            projection_dim=4,
            filter_modules=FILTER,
            grad_checkpointing=checkpointing,
        )
        collect_gradients(
            model=network(family),
            data=data,
            processor=GradientProcessor(projection_dim=4),
            cfg=cfg,
            batches=BATCHES,
        )
        grads[checkpointing] = load_module_gradients(cfg.partial_run_path)

    assert grads[False].keys() == grads[True].keys()
    for name in grads[False]:
        expected = torch.tensor(grads[False][name])
        torch.testing.assert_close(torch.tensor(grads[True][name]), expected)


def test_first_run_keeps_no_activations(tmp_path: Path):
    """Between the two runs autograd saves less and the hooks have collected
    nothing. A layer's own forward is restored afterwards."""
    model = network("mixtral")
    collector = CovarianceCollector(
        model=model.base_model, path=str(tmp_path), dtype=torch.float64
    )
    x = torch.randint(0, 64, (2, 6), device=model.device)
    mask = torch.ones_like(x, dtype=torch.bool)

    saved = {}
    for checkpointing in (False, True):
        sizes = []
        with (
            grad_checkpointing(model, collector, checkpointing),
            collector.with_batch(mask),
        ):
            before = sum(collector.num_positions.values())
            with torch.autograd.graph.saved_tensors_hooks(
                lambda t: sizes.append(t.numel()) or t, lambda t: t
            ):
                hidden = model.base_model(x).last_hidden_state
            collected = sum(collector.num_positions.values()) - before
            assert (collected == 0) == checkpointing
            hidden.sum().backward()
            assert sum(collector.num_positions.values()) > before
        saved[checkpointing] = sum(sizes)

    assert saved[True] < saved[False] / 4
    assert all("forward" not in vars(layer) for layer in get_layer_list(model))
