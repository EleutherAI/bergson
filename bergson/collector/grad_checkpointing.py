"""Gradient checkpointing: rerun each layer in the backward pass instead of keeping
its activations."""

from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Iterator

import torch
import torch.nn as nn
from peft import PeftModel
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from transformers import Cache, PreTrainedModel

from bergson.utils.utils import get_layer_list, start_gradient

if TYPE_CHECKING:
    from bergson.collector.collector import HookCollectorBase


@contextmanager
def grad_checkpointing(
    model: PreTrainedModel | PeftModel, collector: "HookCollectorBase", enabled: bool
) -> Iterator[None]:
    """Run ``model``'s layers without saving activations, then run each a second
    time when the backward pass reaches it, with ``collector``'s hooks active only
    in the second run. Does nothing unless ``enabled``."""
    if not enabled:
        yield
        return

    collected = {collector.model.get_submodule(name) for name in collector.target_info}

    def checkpointed(forward, collects, *args, **kwargs):
        # A pass without gradients, such as a FOOF fit's, never comes back
        if not torch.is_grad_enabled():
            return forward(*args, **kwargs)

        tensors = [a for a in (*args, *kwargs.values()) if isinstance(a, Tensor)]
        if not any(t.requires_grad for t in tensors):
            # Nor does the backward pass come back to a layer before the first
            # one with a module to collect
            if not collects:
                return forward(*args, **kwargs)
            if args:
                args = (start_gradient(args[0]), *args[1:])
            else:
                first = next(k for k, v in kwargs.items() if isinstance(v, Tensor))
                kwargs[first] = start_gradient(kwargs[first])

        # The second run would add its keys and values to the cache again
        kwargs = {k: None if isinstance(v, Cache) else v for k, v in kwargs.items()}

        def run(*args: Any):
            # Reentrant checkpointing turns gradients on for the second run only
            collector.hooks_paused = not torch.is_grad_enabled()
            try:
                return forward(*args, **kwargs)
            finally:
                collector.hooks_paused = False

        return checkpoint(run, *args, use_reentrant=True)

    # An instance attribute, so that FSDP's hooks on the layer run around it
    layers: nn.ModuleList = get_layer_list(model)  # type: ignore[arg-type]
    replaced = [vars(layer).get("forward") for layer in layers]
    for layer in layers:
        collects = any(module in collected for module in layer.modules())
        layer.forward = partial(checkpointed, layer.forward, collects)
    try:
        yield
    finally:
        for layer, forward in zip(layers, replaced):
            del layer.forward
            if forward is not None:
                layer.forward = forward
