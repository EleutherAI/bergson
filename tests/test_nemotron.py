from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention.bias import CausalBias
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from bergson.collection import collect_gradients
from bergson.collector.gradient_collectors import GradientCollector
from bergson.collector.nemotron import nemotron_causal_mask
from bergson.config import IndexConfig
from bergson.gradients import GradientProcessor
from bergson.utils.batch_size import _fits


class NemotronHModel:
    """Mimic the remote backbone's mask builder without loading model weights."""

    def __init__(self):
        self.config = SimpleNamespace(
            model_type="nemotron_h", _attn_implementation="sdpa", sliding_window=None
        )

    def _update_causal_mask(self, attention_mask, input_tensor, cache_position):
        if attention_mask is not None:
            return attention_mask
        length = input_tensor.shape[1]
        return input_tensor.new_full((length, length), -torch.inf).triu_(1)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
        ),
    ],
)
def test_nemotron_sdpa(device):
    model = NemotronHModel()
    attention = SimpleNamespace(num_key_value_groups=2, is_causal=True)
    size = 17
    positions = torch.arange(size, device=device)
    x = torch.empty(2, size, 64, device=device)
    generator = torch.Generator(device=device).manual_seed(123)
    q, k, v = [
        torch.randn(
            2, heads, size, 16, device=device, requires_grad=True, generator=generator
        )
        for heads in (4, 2, 2)
    ]

    def run(mask):
        y, _ = sdpa_attention_forward(attention, q, k, v, mask)
        # A loss on selected tokens must still see their whole causal prefix.
        return y, *torch.autograd.grad(y[:, 4::3].sum(), (q, k, v))

    expected = run(model._update_causal_mask(None, x, positions))
    with nemotron_causal_mask(model):
        mask = model._update_causal_mask(None, x, positions)
        assert isinstance(mask, CausalBias)
        actual = run(mask)
    assert "_update_causal_mask" not in vars(model)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_nemotron_preserves_explicit_masks_and_cache_positions():
    model = NemotronHModel()
    x = torch.rand(1, 4, 8)
    positions = torch.arange(4)
    explicit = torch.tensor([[0, 1, 1, 1]])
    with nemotron_causal_mask(model):
        assert model._update_causal_mask(explicit, x, positions) is explicit
        for pos in (None, positions + 1, positions.flip(0)):
            assert not isinstance(model._update_causal_mask(None, x, pos), CausalBias)


def test_nemotron_only_patches_supported_backbone():
    model = NemotronHModel()
    other = torch.nn.Linear(8, 8)
    with nemotron_causal_mask(other):
        assert not hasattr(other, "_update_causal_mask")
    model.config._attn_implementation = "eager"
    with nemotron_causal_mask(model):
        assert "_update_causal_mask" not in vars(model)
    model.config._attn_implementation = "sdpa"
    model.config.sliding_window = 4
    with nemotron_causal_mask(model):
        assert "_update_causal_mask" not in vars(model)
    model.config.sliding_window = None
    with nemotron_causal_mask(model):
        installed = model._update_causal_mask
        with nemotron_causal_mask(model):
            assert model._update_causal_mask is installed


def test_restore_after_interruption():
    model = NemotronHModel()
    with pytest.raises(RuntimeError, match="interrupted"):
        with nemotron_causal_mask(model):
            raise RuntimeError("interrupted")
    assert "_update_causal_mask" not in vars(model)


def test_collection_and_batch_size_probe_use_causal_bias(tmp_path, model, dataset):
    masks = []
    base = model.base_model

    class NemotronHModel(type(base)):
        def _update_causal_mask(self, attention_mask, input_tensor, cache_position):
            return None

        def forward(self, input_ids, **kwargs):
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            x = self.embed_tokens(input_ids)
            masks.append(self._update_causal_mask(None, x, positions))
            return super().forward(input_ids, **kwargs)

    base.__class__ = NemotronHModel
    base.config.model_type = "nemotron_h"
    base.config.sliding_window = None
    base.config._attn_implementation = "sdpa"

    cfg = IndexConfig(run_path=str(tmp_path), token_batch_size=1024)
    processor = GradientProcessor(projection_dim=4)
    collect_gradients(model=model, data=dataset, processor=processor, cfg=cfg)
    assert masks and all(isinstance(m, CausalBias) for m in masks)

    masks.clear()
    collector = GradientCollector(
        model=base, cfg=cfg, processor=processor, data=dataset
    )
    assert _fits(cfg, model, dataset, collector, [[0, 1]])
    assert masks and all(isinstance(m, CausalBias) for m in masks)
