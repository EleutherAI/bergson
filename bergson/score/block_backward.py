"""Backward passes that hold one transformer block's activations at a time.

A forward pass saves each block's input. The gradient with respect to the
last block's output comes from a backward pass through only the layers after
it, and each block then reruns from its saved input to take that gradient to
its own input.
"""

from collections.abc import Callable
from typing import Any

import torch
from peft import PeftModel
from torch import Tensor, nn
from torch.func import functional_call, grad
from transformers import PreTrainedModel


def decoder_blocks(model: PreTrainedModel | PeftModel) -> list[tuple[str, nn.Module]]:
    """The model's transformer blocks, named as in ``model.named_modules()``."""
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    kinds = set(getattr(base, "_no_split_modules", None) or [])
    blocks: list[tuple[str, nn.Module]] = [
        (n, m) for n, m in model.named_modules() if type(m).__name__ in kinds
    ]
    if not blocks:
        raise ValueError(f"Can't find {type(base).__name__}'s transformer blocks.")
    return blocks


def _output(out: Any) -> Tensor:
    return out[0] if isinstance(out, tuple) else out


def _block_params(params: dict[str, Tensor], name: str) -> dict[str, Tensor]:
    return {
        key[len(name) + 1 :]: value
        for key, value in params.items()
        if key.startswith(name + ".")
    }


def last_block_gradient(
    model: PreTrainedModel | PeftModel,
    params: dict[str, Tensor],
    inputs: dict[str, Any],
    loss: Callable[[Tensor], tuple[Tensor, Any]],
) -> tuple[Tensor, Any, list[tuple[Tensor, Callable[[Tensor], Tensor]]]]:
    """Run the model on ``inputs`` and return the gradient of ``loss`` of its
    logits with respect to the last block's output, ``loss``'s second output,
    and, last block first, each block's input with a function that reruns the
    block from it."""
    blocks = decoder_blocks(model)
    block_inputs = []
    block_outputs = []

    def save_input(module, args, kwargs):
        block_inputs.append((args, kwargs))

    def save_output(module, args, output):
        block_outputs.append(_output(output))

    def loss_from_last_block(probe: Tensor) -> tuple[Tensor, Any]:
        def add_probe(module, args, output):
            if _output(output).shape != probe.shape:
                raise ValueError(
                    f"Expected the last transformer block to return hidden "
                    f"states of shape {list(probe.shape)}, but it returned "
                    f"{list(_output(output).shape)}."
                )
            if isinstance(output, tuple):
                return (output[0] + probe, *output[1:])
            return output + probe

        hook = blocks[-1][1].register_forward_hook(add_probe)
        try:
            # A cache would grow each time a block reruns.
            run_inputs = dict(inputs, use_cache=False)
            logits = functional_call(model, params, (), run_inputs).logits
        finally:
            hook.remove()
        return loss(logits)

    hooks = [
        hook
        for _, block in blocks
        for hook in (
            block.register_forward_pre_hook(save_input, with_kwargs=True),
            block.register_forward_hook(save_output),
        )
    ]
    try:
        input_ids = inputs["input_ids"]
        width = model.config.get_text_config().hidden_size
        probe = torch.zeros(
            *input_ids.shape, width, device=input_ids.device, dtype=model.dtype
        )
        grad_h, aux = grad(loss_from_last_block, has_aux=True)(probe)
    finally:
        for hook in hooks:
            hook.remove()
    if len(block_inputs) != len(blocks):
        raise ValueError(
            f"Expected each of the model's {len(blocks)} transformer blocks to "
            f"run once, but they ran {len(block_inputs)} times."
        )
    for (args, _), previous in zip(block_inputs[1:], block_outputs):
        if not args or args[0] is not previous:
            raise ValueError(
                "Expected each transformer block's first argument to be the "
                "previous block's output."
            )

    def rerun(
        name: str, block: nn.Module, args: tuple, kwargs: dict
    ) -> Callable[[Tensor], Tensor]:
        own = _block_params(params, name)
        return lambda h: _output(functional_call(block, own, (h, *args[1:]), kwargs))

    steps = [
        (args[0], rerun(name, block, args, kwargs))
        for (name, block), (args, kwargs) in zip(blocks, block_inputs)
    ]
    return grad_h, aux, steps[::-1]


class _FirstBlockReached(BaseException):
    def __init__(self, h: Tensor):
        self.h = h


def embedding_gradient(
    model: PreTrainedModel | PeftModel,
    params: dict[str, Tensor],
    inputs: dict[str, Any],
    loss: Callable[[Tensor], tuple[Tensor, Any]],
) -> tuple[Tensor, Tensor, Any]:
    """The output of the model's input embeddings, the gradient of ``loss`` of
    the logits with respect to it, and ``loss``'s second output."""
    grad_h, aux, steps = last_block_gradient(model, params, inputs, loss)
    for h, run in steps:
        grad_h = grad(lambda h: (run(h) * grad_h).sum())(h)

    def first_block_input(
        embeddings: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run the model only as far as its first block, with ``embeddings``
        in place of its input embeddings' output if given, and return that
        output and the block's input."""
        embedded = []

        def replace(module, args, output):
            embedded.append(output)
            return output if embeddings is None else embeddings

        def stop(module, args):
            raise _FirstBlockReached(args[0])

        hooks = [
            model.get_input_embeddings().register_forward_hook(replace),
            decoder_blocks(model)[0][1].register_forward_pre_hook(stop),
        ]
        try:
            functional_call(model, params, (), inputs)
        except _FirstBlockReached as reached:
            return embedded[0], reached.h
        finally:
            for hook in hooks:
                hook.remove()
        raise RuntimeError("The model didn't run its first transformer block.")

    embeddings, _ = first_block_input()
    grad_e = grad(lambda e: (first_block_input(e)[1] * grad_h).sum())(embeddings)
    return embeddings, grad_e, aux
