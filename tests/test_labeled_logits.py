"""The loss is computed only at the positions with a label, a few at a time, and
must backpropagate the same gradients as a loss over every position's logits."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

import bergson.collector.collector as collector
from bergson.collector.collector import (
    fwd_bwd_factory,
    fwd_bwd_hessian_factory,
    token_losses,
)
from bergson.config import HessianConfig, IndexConfig

X = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 0, 0, 0, 0]])
# No document has a label at positions 1, 2 and 6
Y = torch.tensor(
    [[-100, -100, -100, 4, 5, 6, -100, 8]] + [[-100] * 4 + [3] + [-100] * 3]
)
LABELED_POSITIONS = 4


@pytest.fixture(params=[None, 1])
def chunk_numel(request, monkeypatch):
    """All the positions at once, and one at a time."""
    if request.param is not None:
        monkeypatch.setattr(collector, "LOSS_CHUNK_NUMEL", request.param)


def embedding_gradient(model, run):
    """Gradient at the embedding's output from the backward pass in ``run``."""
    grads = []

    def keep_grad(_module, _args, out):
        out.register_hook(lambda g: grads.append(g.clone()))

    handle = model.get_input_embeddings().register_forward_hook(keep_grad)
    result = run()
    handle.remove()
    (grad,) = grads
    return result, grad


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("loss_fn", ["ce", "log_odds"])
def test_gradient_collection_loss(model, chunk_numel, loss_fn, reduction):
    model = model.double()
    advantage = [0.5, -2.0]
    cfg = IndexConfig(run_path="unused", loss_fn=loss_fn, loss_reduction=reduction)

    def every_position():
        losses = token_losses(loss_fn, model(X).logits[:, :-1], Y[:, 1:]).sum(1)
        if reduction == "mean":
            losses = losses / (Y[:, 1:] != -100).sum(1)
        losses = losses * torch.tensor(advantage)
        losses.sum().backward()
        return losses.detach()

    expected = embedding_gradient(model, every_position)
    actual = embedding_gradient(
        model, lambda: fwd_bwd_factory(cfg)(model, X, Y, {"advantage": advantage})
    )
    torch.testing.assert_close(actual, expected, check_dtype=False)


@pytest.mark.parametrize("use_dataset_labels", [True, False])
def test_hessian_loss(model, chunk_numel, monkeypatch, use_dataset_labels):
    model = model.double()
    # Every sample is the model's likeliest token
    monkeypatch.setattr(
        torch, "multinomial", lambda probs, **_: probs.argmax(-1, keepdim=True)
    )
    cfg = IndexConfig(run_path="unused", loss_reduction="mean")
    fwd_bwd = fwd_bwd_hessian_factory(
        cfg, HessianConfig(method="kfac", use_dataset_labels=use_dataset_labels)
    )

    def every_position():
        logits, labels = model(X).logits[:, :-1], Y[:, 1:]
        if not use_dataset_labels:
            labels = logits.argmax(-1).masked_fill(labels == -100, -100)
        losses = F.cross_entropy(logits.mT, labels, reduction="none").sum(1)
        count = (labels != -100).sum(1)
        (losses / count.sqrt()).sum().backward()
        return losses.detach() / count

    expected = embedding_gradient(model, every_position)
    actual = embedding_gradient(model, lambda: fwd_bwd(model, X, Y, {}))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("adapted", [False, True])
def test_output_layer_runs_at_labeled_positions(model, adapted):
    """An output layer with an adapter is collected, so it runs at every one."""
    modules = ["o_proj"] + ["lm_head"] * adapted
    model = get_peft_model(model, LoraConfig(target_modules=modules))
    seen = []
    model.get_submodule("base_model.model.lm_head").register_forward_hook(
        lambda _module, args, _out: seen.append(args[0].shape[1])
    )
    cfg = IndexConfig(run_path="unused")
    fwd_bwd_factory(cfg)(model, X, Y, {})
    assert seen == [X.shape[1] if adapted else LABELED_POSITIONS]


@pytest.mark.parametrize("length", [1, 8])
@pytest.mark.parametrize("use_dataset_labels", [True, False])
def test_batch_without_labels_has_no_loss(model, use_dataset_labels, length):
    x = X[:, :length]
    y = torch.full_like(x, -100)
    cfg = IndexConfig(run_path="unused")
    hessian_cfg = HessianConfig(method="kfac", use_dataset_labels=use_dataset_labels)
    for fwd_bwd in (fwd_bwd_factory(cfg), fwd_bwd_hessian_factory(cfg, hessian_cfg)):
        losses, grad = embedding_gradient(model, lambda: fwd_bwd(model, x, y, {}))
        assert losses.tolist() == [0.0, 0.0]
        assert not grad.any()


@pytest.mark.parametrize("method", ["gradient", "empirical", "sampled"])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_frozen_head_projects_in_chunks(model, monkeypatch, method, reduction):
    model = model.double().eval()
    head = model.get_output_embeddings().requires_grad_(False)
    cfg = IndexConfig(run_path="unused", loss_reduction=reduction, label_smoothing=0.1)
    if method == "gradient":
        run = fwd_bwd_factory(cfg)
    else:
        run = fwd_bwd_hessian_factory(
            cfg, HessianConfig(method="kfac", use_dataset_labels=method == "empirical")
        )
    monkeypatch.setattr(
        torch, "multinomial", lambda probs, **_: probs.argmax(-1, keepdim=True)
    )

    def step():
        return run(model, X, Y, {"advantage": [0.25, -2.0]})

    expected = embedding_gradient(model, step)
    sizes = []
    linear = F.linear

    def track(input, weight, bias=None):
        if weight is head.weight:
            sizes.append(input.size(1))
        return linear(input, weight, bias)

    monkeypatch.setattr(F, "linear", track)
    monkeypatch.setattr(collector, "LOSS_CHUNK_NUMEL", 1)
    actual = embedding_gradient(model, step)
    assert sizes == [1] * LABELED_POSITIONS
    torch.testing.assert_close(actual, expected)
    assert "forward" not in vars(head)


def test_frozen_head_hook_keeps_normal_forward(model, monkeypatch):
    head = model.get_output_embeddings().requires_grad_(False)
    monkeypatch.setattr(collector, "LOSS_CHUNK_NUMEL", 1)
    sizes = []

    def scale(_module, args, output):
        sizes.append(args[0].size(1))
        return output * 2

    head.register_forward_hook(scale)
    cfg = IndexConfig(run_path="unused")
    actual = fwd_bwd_factory(cfg)(model, X, Y, {})
    assert sizes == [LABELED_POSITIONS]
    expected = token_losses("ce", model(X).logits[:, :-1], Y[:, 1:]).sum(1)
    torch.testing.assert_close(actual, expected)


def test_chunked_head_restored_on_error(model, monkeypatch):
    head = model.get_output_embeddings().requires_grad_(False)
    monkeypatch.setattr(collector, "LOSS_CHUNK_NUMEL", 1)

    def fail(*args):
        raise RuntimeError("loss failed")

    with pytest.raises(RuntimeError, match="loss failed"):
        collector.backward_labeled(model, X, Y, 1.0, fail)
    assert "forward" not in vars(head)
    assert model(X).logits.size(-1) == head.out_features


class NemotronHForCausalLM(torch.nn.Module):
    """A frozen head that projects every position and upcasts the result."""

    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(8, 16).double().requires_grad_(False)
        self.dtype = torch.float64

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.lm_head(input_ids).float())


def test_chunked_head_upcasts_and_skips_the_last_position(monkeypatch):
    model = NemotronHForCausalLM()
    cfg = IndexConfig(run_path="unused", loss_reduction="mean")
    run = fwd_bwd_hessian_factory(
        cfg, HessianConfig(method="kfac", use_dataset_labels=True)
    )
    x = torch.randn(*X.shape, 8, dtype=torch.float64, requires_grad=True)
    expected = run(model, x, Y, {}), x.grad
    x.grad = None
    monkeypatch.setattr(collector, "LOSS_CHUNK_NUMEL", 2 * 16 * 3)
    assert collector._chunkable_head(model, Y[:, 1:]) is model.lm_head
    actual = run(model, x, Y, {}), x.grad
    torch.testing.assert_close(actual, expected)
    assert not x.grad[:, -1].any()


def test_unknown_logit_transform_keeps_normal_forward(monkeypatch):
    class SoftCap(NemotronHForCausalLM):
        def forward(self, input_ids):
            return SimpleNamespace(logits=super().forward(input_ids).logits.tanh())

    model = SoftCap()
    monkeypatch.setattr(collector, "LOSS_CHUNK_NUMEL", 1)
    assert collector._chunkable_head(model, Y[:, 1:]) is None
