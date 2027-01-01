"""Causal attention for the Nemotron-H remote model while collecting gradients."""

from contextlib import contextmanager
from inspect import signature
from typing import Any, Iterator

import torch
from torch import Tensor
from torch.nn.attention.bias import causal_upper_left


@contextmanager
def nemotron_causal_mask(model: Any) -> Iterator[None]:
    """Let SDPA apply causality without allocating a square mask.

    The remote Nemotron-H model builds a dense mask in the backbone. Passing
    None instead would make each attention layer build it again. PyTorch's
    causal bias passes through both and dispatches SDPA with is_causal=True.
    """
    if type(model).__name__ != "NemotronHModel":
        yield
        return

    original = getattr(model, "_update_causal_mask", None)
    if (
        not callable(original)
        or "_update_causal_mask" in vars(model)
        or model.config.model_type != "nemotron_h"
        or getattr(model.config, "_attn_implementation", None) != "sdpa"
        or getattr(model.config, "sliding_window", None)
        or tuple(signature(original).parameters)
        != ("attention_mask", "input_tensor", "cache_position")
    ):
        yield
        return

    def update(
        attention_mask: Tensor | None,
        input_tensor: Tensor,
        cache_position: Tensor | None,
    ) -> Tensor | None:
        length = input_tensor.shape[1]
        if (
            attention_mask is None
            and input_tensor.device.type in ("cpu", "cuda")
            and cache_position is not None
            and torch.equal(
                cache_position, torch.arange(length, device=input_tensor.device)
            )
        ):
            return causal_upper_left(length, length)
        return original(attention_mask, input_tensor, cache_position)

    model._update_causal_mask = update
    try:
        yield
    finally:
        del model._update_causal_mask
