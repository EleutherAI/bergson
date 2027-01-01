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
from torch.func import functional_call, grad, vjp
from transformers import PreTrainedModel

from bergson.collector.collector import logits_at, position_chunks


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


def _device(module: nn.Module) -> torch.device:
    return next(module.parameters()).device


def dot_with_gradient(x: Tensor, grad_x: Tensor) -> Tensor:
    """``x`` dotted with a gradient that may be on another GPU."""
    return (x * grad_x.to(x.device)).sum()


def _block_params(params: dict[str, Tensor], name: str) -> dict[str, Tensor]:
    return {
        key[len(name) + 1 :]: value
        for key, value in params.items()
        if key.startswith(name + ".")
    }


def _check_head_on_device(
    model: PreTrainedModel | PeftModel,
    blocks: list[tuple[str, nn.Module]],
    device: torch.device,
):
    """Raise unless the layers after the last block, such as the final norm and
    the output layer, are on its ``device``, as the backward pass from the loss
    to the last block can't cross GPUs."""
    in_blocks = {id(p) for _, block in blocks for p in block.parameters()}
    embedding = {id(p) for p in model.get_input_embeddings().parameters()}
    output = model.get_output_embeddings()
    head = [p for p in model.parameters() if id(p) not in in_blocks | embedding]
    head += list(output.parameters()) if output is not None else []
    elsewhere = {p.device for p in head} - {device}
    if elsewhere:
        raise ValueError(
            f"The layers after the last transformer block are on "
            f"{sorted(map(str, elsewhere))}, not on its {device}, as when "
            "device_map_auto keeps an output layer tied to the input embeddings "
            "on the first GPU. input_slope and input_window need them on the "
            "last block's GPU; exact input and output don't."
        )


def last_block_gradient(
    model: PreTrainedModel | PeftModel,
    params: dict[str, Tensor],
    inputs: dict[str, Any],
    keep: Tensor,
    losses: Callable[[Tensor, slice], Tensor],
) -> tuple[Tensor, Tensor, list[tuple[Tensor, Callable[[Tensor], Tensor]]]]:
    """Run the model on ``inputs`` and return the gradient of the sum of its
    loss terms with respect to the last block's output, the terms ``[batch,
    len(keep)]``, and, last block first, each block's input with a function that
    reruns the block from it.

    ``losses`` maps the logits at a slice of the positions ``keep`` to their
    loss terms. It runs on a few positions at a time, like
    ``backward_in_chunks``.

    ``torch.func.grad`` can't differentiate across GPUs, so when the model is
    split across several, the logits and loss are on the last block's GPU and
    each block's input is on its own."""
    blocks = decoder_blocks(model)
    last_device = _device(blocks[-1][1])
    _check_head_on_device(model, blocks, last_device)
    # A split model returns its logits on its inputs' device.
    inputs = {
        key: value.to(last_device) if isinstance(value, Tensor) else value
        for key, value in inputs.items()
    }
    block_inputs = []
    block_outputs = []

    def save_input(module, args, kwargs):
        block_inputs.append((args, kwargs))

    def save_output(module, args, output):
        block_outputs.append(_output(output))

    def logits_from_last_block(probe: Tensor) -> Tensor:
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

        def run(**kwargs) -> Tensor:
            # A cache would grow each time a block reruns.
            run_inputs = dict(inputs, use_cache=False, **kwargs)
            return functional_call(model, params, (), run_inputs).logits

        hook = blocks[-1][1].register_forward_hook(add_probe)
        try:
            return logits_at(model, run, keep)
        finally:
            hook.remove()

    def chunk_loss(part: Tensor, chunk: slice) -> tuple[Tensor, Tensor]:
        terms = losses(part, chunk)
        return terms.sum(), terms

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
            *input_ids.shape, width, device=last_device, dtype=model.dtype
        )
        logits, pullback, *_ = vjp(logits_from_last_block, probe)
        terms = []
        # Each chunk's gradient replaces its logits, whose values the vjp didn't save.
        for chunk in position_chunks(logits):
            logits[:, chunk], part_terms = grad(chunk_loss, has_aux=True)(
                logits[:, chunk], chunk
            )
            terms.append(part_terms)
        (grad_h,) = pullback(logits)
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
        (args[0].to(_device(block)), rerun(name, block, args, kwargs))
        for (name, block), (args, kwargs) in zip(blocks, block_inputs)
    ]
    return grad_h, torch.cat(terms, dim=1), steps[::-1]


class _FirstBlockReached(BaseException):
    def __init__(self, h: Tensor):
        self.h = h


def embedding_gradient(
    model: PreTrainedModel | PeftModel,
    params: dict[str, Tensor],
    inputs: dict[str, Any],
    keep: Tensor,
    losses: Callable[[Tensor, slice], Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    """The output of the model's input embeddings, the gradient of the sum of
    the loss terms with respect to it, and the terms, as ``last_block_gradient``
    finds them."""
    grad_h, terms, steps = last_block_gradient(model, params, inputs, keep, losses)
    for h, run in steps:
        grad_h = grad(lambda h: dot_with_gradient(run(h), grad_h))(h)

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
    grad_e = grad(lambda e: dot_with_gradient(first_block_input(e)[1], grad_h))(
        embeddings
    )
    return embeddings, grad_e, terms
