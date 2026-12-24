"""The MAGIC trainer keeps tied weights as one parameter."""

import copy
import tempfile

import torch
import torchopt
from datasets import Dataset
from torchopt.pytree import tree_iter
from transformers import AutoModelForCausalLM, GPT2Config

from bergson.distributed import grad_tree
from bergson.magic import BackwardState, DataStream, Trainer
from bergson.utils.math import weighted_causal_lm_ce


def _tiny_gpt2():
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=32,
        n_positions=16,
        n_embd=8,
        n_layer=1,
        n_head=2,
        resid_pdrop=0.0,
        attn_pdrop=0.0,
        embd_pdrop=0.0,
    )
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
    model.loss_function = weighted_causal_lm_ce
    return model


def test_tied_embedding_steps_like_torch_adamw():
    """One trainer step on a tied GPT-2 matches torch AdamW on the same model:
    the shared weight gets the summed gradient and one update."""
    model = _tiny_gpt2()
    reference = copy.deepcopy(model)
    x = torch.randint(0, 32, (4, 12))
    batch = {"input_ids": x, "labels": x.clone()}

    opt = torchopt.adamw(1e-2, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1)
    trainer, state = Trainer.initialize(model, opt)
    assert "lm_head.weight" not in state.params
    state = trainer.step(state, batch, inplace=True)

    ref_opt = torch.optim.AdamW(
        reference.parameters(), lr=1e-2, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1
    )
    reference(**batch).loss.backward()
    ref_opt.step()

    for name, param in reference.named_parameters():
        torch.testing.assert_close(state.params[name], param, atol=1e-6, rtol=1e-5)


def _dataset() -> Dataset:
    rows = [
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
        [11, 12, 13, 14, 15],
        [16, 17, 18, 19, 20],
    ]
    return Dataset.from_dict(
        {"input_ids": rows, "labels": rows, "attention_mask": [[1] * 5] * 4}
    )


def _optimizer():
    return torchopt.adamw(1e-2, betas=(0.9, 0.99), eps_root=1e-2, weight_decay=0.1)


def _query(dataset):
    batch = DataStream(dataset, batch_size=len(dataset), device="cpu")[0]
    del batch["example_weight"]
    return batch


def _final_query_loss(dataset, weights):
    model = _tiny_gpt2()
    trainer, state = Trainer.initialize(model, _optimizer())
    stream = DataStream(dataset, batch_size=2, device="cpu")
    stream.weights.data.copy_(weights)
    with tempfile.TemporaryDirectory() as ckpt_dir:
        state = trainer.train(state, stream, inplace=True, save_dir=ckpt_dir)
        with state.activate(model), torch.no_grad():
            return model(**_query(dataset)).loss.item()


def test_tied_embedding_magic_matches_finite_difference():
    """MAGIC scores on a tied GPT-2 match finite differences of the query loss."""
    dataset = _dataset()
    model = _tiny_gpt2()
    trainer, fwd_state = Trainer.initialize(model, _optimizer())
    stream = DataStream(dataset, batch_size=2, device="cpu")
    with tempfile.TemporaryDirectory() as ckpt_dir:
        fwd_state = trainer.train(fwd_state, stream, inplace=True, save_dir=ckpt_dir)
        with fwd_state.activate(model) as params:
            loss = model(**_query(dataset)).loss
            query_grads = {
                k: g.detach()
                for k, g in grad_tree(loss, params, create_graph=False).items()
            }
        opt_grads = [
            torch.zeros_like(buf)
            for buf in tree_iter(fwd_state.opt_state)
            if isinstance(buf, torch.Tensor) and buf.is_floating_point()
        ]
        bwd_state = BackwardState(
            query_grads, opt_grads, torch.zeros_like(stream.weights)
        )
        stream.requires_grad = True
        bwd_state = trainer.backward(
            ckpt_dir, stream, bwd_state, fwd_state, inplace=True, cleanup=True
        )
    scores = bwd_state.weight_grads.detach().cpu()

    w0 = torch.ones(len(dataset))
    eps = 1e-2
    for i in range(len(dataset)):
        wp, wm = w0.clone(), w0.clone()
        wp[i] += eps
        wm[i] -= eps
        fd = (_final_query_loss(dataset, wp) - _final_query_loss(dataset, wm)) / (
            2 * eps
        )
        torch.testing.assert_close(scores[i], torch.tensor(fd), atol=1e-4, rtol=0.05)
