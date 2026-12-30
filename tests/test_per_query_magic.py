"""Per-query MAGIC scoring (`query.aggregation="none"`).

`compute_per_query_magic_scores` runs one backward per query, sharing the
forward, to produce a ``[num_train_docs, num_query_docs]`` score matrix. Because
the backward is linear in the query cotangent, the mean over queries of the
per-query scores must equal the aggregate-query MAGIC score (a single backward
whose cotangent is the mean of the per-query gradients) — exactly, when the
queries have equal token counts so that the aggregate mean-over-tokens loss is
the uniform mean of the per-query losses. That identity is the correctness gate.
"""

import os
import tempfile

import pytest
import torch
import torchopt
from datasets import Dataset
from torchopt.pytree import tree_iter

from bergson.config.config import QuerySetConfig
from bergson.distributed import grad_tree
from bergson.magic import BackwardState, DataStream, Trainer
from bergson.magic.cli import compute_per_query_magic_scores
from bergson.magic.config import MagicConfig
from bergson.training.data_stream import (
    Padding,
    mask_padded_rows,
    pad_dataset_to_batch_size,
)
from bergson.training.query import compute_query_gradients
from bergson.utils.math import weighted_causal_lm_ce
from bergson.validate import mean_query_loss, per_doc_query_losses

TINY = "trl-internal-testing/tiny-Phi3ForCausalLM-3"


def _model():
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(TINY)
    m = AutoModelForCausalLM.from_config(
        cfg, torch_dtype=torch.float32, attn_implementation="eager"
    )
    m.loss_function = weighted_causal_lm_ce
    m.requires_grad_(True)
    return m


def _equal_length_docs(n, seqlen=5, start=1):
    ids = [[start + i * seqlen + j for j in range(seqlen)] for i in range(n)]
    return Dataset.from_dict(
        {"input_ids": ids, "labels": ids, "attention_mask": [[1] * seqlen] * n}
    )


def _aggregate_magic_score(trainer, model, fwd_state, stream, ckpt_dir, query_ds):
    """Single backward with cotangent = mean over the query docs' gradients."""
    with fwd_state.activate(model) as params:
        qstream = DataStream(query_ds, batch_size=len(query_ds), device="cpu")
        batch = qstream[0]
        del batch["example_weight"]
        loss = model(
            **batch
        ).loss  # mean over all query tokens (equal length → uniform)
        qgrads = {k: g.detach().clone() for k, g in grad_tree(loss, params).items()}
        opt_grads = [
            torch.zeros_like(b)
            for b in tree_iter(fwd_state.opt_state)
            if isinstance(b, torch.Tensor) and b.is_floating_point()
        ]
        bwd = BackwardState(qgrads, opt_grads, torch.zeros_like(stream.weights))
    stream.requires_grad = True
    bwd = trainer.backward(
        ckpt_dir, stream, bwd, fwd_state, inplace=True, cleanup=False
    )
    return bwd.weight_grads.detach().cpu()


def test_per_query_mean_reproduces_aggregate():
    model = _model()
    optimizer = torchopt.adamw(1e-4, betas=(0.95, 0.975), eps_root=1e-2)
    trainer, fwd_state = Trainer.initialize(model, optimizer)

    # Multi-step training so the backward is non-trivial.
    train_ds = _equal_length_docs(4, start=1)
    stream = DataStream(train_ds, batch_size=1, device="cpu")
    assert len(stream) == 4

    query_ds = _equal_length_docs(3, start=100)  # equal token counts

    with tempfile.TemporaryDirectory() as run_path:
        ckpts = f"{run_path}/checkpoints"
        fwd_state = trainer.train(fwd_state, stream, inplace=True, save_dir=ckpts)

        run_cfg = MagicConfig(run_path=run_path)
        run_cfg.query.prompt_column = "input_ids"

        # Snapshot final state so the aggregate reference starts where per-query does.
        agg = _aggregate_magic_score(trainer, model, fwd_state, stream, ckpts, query_ds)

        stream.requires_grad = True
        per_query = compute_per_query_magic_scores(
            trainer,
            ckpts,
            stream,
            fwd_state,
            model,
            query_ds,
            num_query_docs=len(query_ds),
            run_cfg=run_cfg,
            world_size=1,
            global_rank=0,
            padding=Padding(),
        )

    # Shape: rows = train docs, cols = queries (validate_scores layout).
    assert per_query.shape == (len(train_ds), len(query_ds))
    assert torch.isfinite(per_query).all()
    # Queries are distinct (different cotangents → different score columns).
    assert not torch.allclose(per_query[:, 0], per_query[:, 1])
    # Correctness gate: mean over queries == aggregate-query score.
    torch.testing.assert_close(per_query.mean(dim=1), agg, atol=1e-6, rtol=1e-4)


def test_per_query_scores_saved_incrementally():
    """Each query is written to per_query/q{i}.pt as it completes (crash-safe)."""
    import os

    model = _model()
    optimizer = torchopt.adamw(1e-4, betas=(0.95, 0.975), eps_root=1e-2)
    trainer, fwd_state = Trainer.initialize(model, optimizer)
    stream = DataStream(_equal_length_docs(3), batch_size=1, device="cpu")
    query_ds = _equal_length_docs(2, start=100)

    with tempfile.TemporaryDirectory() as run_path:
        ckpts = f"{run_path}/checkpoints"
        fwd_state = trainer.train(fwd_state, stream, inplace=True, save_dir=ckpts)
        run_cfg = MagicConfig(
            run_path=run_path, query=QuerySetConfig(aggregation="none")
        )
        run_cfg.query.prompt_column = "input_ids"
        stream.requires_grad = True
        compute_per_query_magic_scores(
            trainer,
            ckpts,
            stream,
            fwd_state,
            model,
            query_ds,
            num_query_docs=2,
            run_cfg=run_cfg,
            world_size=1,
            global_rank=0,
            padding=Padding(),
        )
        assert os.path.exists(f"{run_path}/per_query/q0.pt")
        assert os.path.exists(f"{run_path}/per_query/q1.pt")


def test_per_query_scores_only_real_queries_when_padded():
    """A query set padded to fill a batch must yield one score column per real
    query, not per padded row (the pads are copies of the last real query)."""
    model = _model()
    optimizer = torchopt.adamw(1e-4, betas=(0.95, 0.975), eps_root=1e-2)
    trainer, fwd_state = Trainer.initialize(model, optimizer)
    stream = DataStream(_equal_length_docs(3), batch_size=1, device="cpu")
    query_ds = _equal_length_docs(3, start=100)

    # run_magic pads the query set to a batch_size multiple with weight-0 rows.
    padded_ds, num_query_docs, query_padding = pad_dataset_to_batch_size(
        query_ds, 4, len(query_ds), "Query", 0
    )
    assert len(padded_ds) == 4 and query_padding.num_rows == 1
    assert num_query_docs - query_padding.num_docs == len(query_ds)

    with tempfile.TemporaryDirectory() as run_path:
        ckpts = f"{run_path}/checkpoints"
        fwd_state = trainer.train(fwd_state, stream, inplace=True, save_dir=ckpts)
        run_cfg = MagicConfig(
            run_path=run_path, query=QuerySetConfig(aggregation="none")
        )
        run_cfg.query.prompt_column = "input_ids"
        stream.requires_grad = True
        per_query = compute_per_query_magic_scores(
            trainer,
            ckpts,
            stream,
            fwd_state,
            model,
            padded_ds,
            num_query_docs - query_padding.num_docs,
            run_cfg=run_cfg,
            world_size=1,
            global_rank=0,
            padding=Padding(),
        )
        assert per_query.shape == (3, len(query_ds))
        import os

        assert not os.path.exists(f"{run_path}/per_query/q3.pt")


def _per_query_run(tmp_path, attribute_tokens: bool, num_docs=5, seq_len=8, n_query=2):
    """Run worker() in per-query mode; return (scores, doc_ids).

    num_docs=5 at batch_size 4 pads by 3 rows, where padding.num_docs is 1 but
    pad_count is 3 — the gap a rank-blind trim falls into.
    """
    from bergson.config.config import DataConfig
    from bergson.magic.cli import worker

    def ds(n):
        toks = [[(d * seq_len + t) % 50 + 1 for t in range(seq_len)] for d in range(n)]
        return Dataset.from_dict(
            {
                "input_ids": toks,
                "labels": toks,
                "doc_ids": [[d] * seq_len for d in range(n)],
                "length": [seq_len] * n,
            }
        )

    run_path = tmp_path / ("tok" if attribute_tokens else "doc")
    run_cfg = MagicConfig(
        run_path=str(run_path),
        model="EleutherAI/pythia-14m",
        data=DataConfig(dataset="unused", chunk_length=seq_len),
        query=QuerySetConfig(dataset="unused", aggregation="none"),
        batch_size=4,
        attribute_tokens=attribute_tokens,
        skip_validation=True,
    )
    worker(0, 0, 1, ds(num_docs), ds(n_query), num_docs, n_query, run_cfg)

    import numpy as np

    from bergson.data import load_scores_loss_signed

    scores, _ = load_scores_loss_signed(str(run_path / "scores"))
    doc_ids = run_path / "scores" / "doc_ids.npy"
    return scores, (torch.from_numpy(np.load(doc_ids)) if doc_ids.exists() else None)


def test_per_query_per_token_aggregates_to_per_doc(tmp_path):
    """Per-token per-query scores are [docs, seq_len, queries], and summing
    them over each document's tokens reproduces the per-doc per-query run."""
    per_tok, doc_ids = _per_query_run(tmp_path, attribute_tokens=True)
    per_doc, _ = _per_query_run(tmp_path, attribute_tokens=False)
    num_docs, n_query = per_doc.shape

    assert per_tok.shape == (num_docs, 8, n_query), f"got {tuple(per_tok.shape)}"
    assert doc_ids is not None, "per-token run must write doc_ids.pt"
    assert doc_ids.shape == per_tok.shape[:2]

    agg = torch.zeros(num_docs, n_query, dtype=torch.float64)
    agg.scatter_add_(
        0,
        doc_ids.reshape(-1, 1).expand(-1, n_query),
        per_tok.reshape(-1, n_query).to(torch.float64),
    )

    torch.testing.assert_close(agg, per_doc.to(torch.float64), atol=1e-5, rtol=1e-4)


def test_chunked_query_set_rejected_for_per_query():
    """Rejected at config time, before a run trains for hours."""

    with pytest.raises(ValueError, match="query.chunk_length must be 0"):
        MagicConfig(
            run_path="x",
            query=QuerySetConfig(chunk_length=32, aggregation="none"),
        )

    # Chunked query sets are fine for the aggregate-query backward.
    MagicConfig(
        run_path="x",
        query=QuerySetConfig(chunk_length=32, aggregation="mean"),
    )


def test_query_eval_ignores_padding_and_grad_accum():
    """Padding rows are zero-weight copies of the last query document, and
    micro-batching only changes the memory footprint. Neither moves the query
    loss, the per-document losses or the query gradient."""
    grad_accum_steps = 4
    model = _model()
    _, fwd_state = Trainer.initialize(model, torchopt.adamw(1e-4))
    model.eval()
    ids = [list(range(10, 10 + n)) for n in (4, 7, 5, 8)]  # Unequal lengths
    query_ds = Dataset.from_dict({"input_ids": ids, "labels": ids})
    plain = DataStream(query_ds, batch_size=4, device="cpu")
    padded_ds, n_docs, padding = pad_dataset_to_batch_size(query_ds, 16, 4, "Query", 0)
    padded = DataStream(padded_ds, 16, device="cpu", weight_shape=(n_docs,))
    padding.zero_weights(padded.weights.data)

    batch, live = mask_padded_rows(padded[0])
    assert live and batch["input_ids"].shape[0] == 16
    assert int((batch["labels"] != -100).any(dim=1).sum()) == 4

    grads, _ = compute_query_gradients(
        fwd_state, model, padded, grad_accum_steps=grad_accum_steps
    )
    want, _ = compute_query_gradients(fwd_state, model, plain)
    with fwd_state.activate(model):
        per_doc = per_doc_query_losses(model, padded, n_docs, grad_accum_steps)[:4]
        loss = mean_query_loss(model, padded, grad_accum_steps)
        torch.testing.assert_close(per_doc, per_doc_query_losses(model, plain, 4))
        torch.testing.assert_close(loss, mean_query_loss(model, plain))
    for name in want:
        torch.testing.assert_close(grads[name], want[name], msg=name)
    counts = torch.tensor([len(x) - 1 for x in ids], dtype=torch.float32)
    torch.testing.assert_close(loss, (per_doc * counts).sum() / counts.sum())


def _per_query_resume_setup(tmp_path, num_docs=6, n_query=2):
    """Train a small trajectory and return a per-query scoring runner that
    starts from the final trained state, as the CLI's resume path does."""
    model = _model()
    optimizer = torchopt.adamw(1e-4, betas=(0.95, 0.975), eps_root=1e-2)
    trainer, fwd_state = Trainer.initialize(model, optimizer)
    stream = DataStream(_equal_length_docs(num_docs), batch_size=1, device="cpu")
    query_ds = _equal_length_docs(n_query, start=100)

    ckpts = str(tmp_path / "checkpoints")
    fwd_state = trainer.train(fwd_state, stream, inplace=True, save_dir=ckpts)
    final_state = fwd_state.to("cpu").detach_()

    def run(run_path, resume):
        run_cfg = MagicConfig(
            run_path=str(run_path),
            backward_save_every=1,
            resume=resume,
        )
        run_cfg.query.prompt_column = "input_ids"
        fwd_state.detach_()
        fwd_state.copy_(final_state)
        stream.requires_grad = True
        return compute_per_query_magic_scores(
            trainer,
            ckpts,
            stream,
            fwd_state,
            model,
            query_ds,
            num_query_docs=n_query,
            run_cfg=run_cfg,
            world_size=1,
            global_rank=0,
            padding=Padding(),
        )

    return trainer, ckpts, run


def test_per_query_backward_resumes_mid_query(tmp_path, monkeypatch, capsys):
    """A preempted per-query backward resumes from its last saved state and
    reproduces the uninterrupted scores."""
    trainer, ckpts, run = _per_query_resume_setup(tmp_path)
    clean = run(tmp_path / "clean", resume=False)

    # Preempt query 0 after its second mid-backward save.
    orig_save = Trainer.save_backward_state
    saves = []

    def crashing(self, *args, **kwargs):
        orig_save(self, *args, **kwargs)
        saves.append(args[1])
        if len(saves) == 2:
            raise RuntimeError("preempted")

    monkeypatch.setattr(Trainer, "save_backward_state", crashing)
    with pytest.raises(RuntimeError, match="preempted"):
        run(tmp_path / "crashed", resume=True)
    monkeypatch.setattr(Trainer, "save_backward_state", orig_save)

    state_file = os.path.join(ckpts, "backward_q0_rank0.pt")
    assert os.path.exists(state_file), "interruption must leave a state file"
    capsys.readouterr()

    resumed = run(tmp_path / "crashed", resume=True)
    assert "Resuming backward pass" in capsys.readouterr().out
    assert not os.path.exists(state_file), "state file must be cleaned on success"
    torch.testing.assert_close(resumed, clean)


def test_unsupervised_batch_loss_is_zero():
    """A batch with no supervised token scores 0 rather than 0/0."""
    logits, labels = torch.randn(2, 8, 32), torch.full((2, 8), -100)
    assert weighted_causal_lm_ce(logits, labels) == 0


def _scores_by_group(run_path, queries_per_backward, grad_accum_steps, save_mode):
    """Per-query scores on a 3-step trajectory, `queries_per_backward` at a time."""
    model = _model()
    optimizer = torchopt.adamw(1e-4, betas=(0.95, 0.975), eps_root=1e-2)
    trainer, fwd_state = Trainer.initialize(model, optimizer)
    stream = DataStream(_equal_length_docs(6), batch_size=2, device="cpu")
    query_ds = _equal_length_docs(3, start=100)
    ckpts = f"{run_path}/checkpoints"
    fwd_state = trainer.train(
        fwd_state,
        stream,
        inplace=True,
        save_dir=ckpts,
        save_mode=save_mode,
        grad_accum_steps=grad_accum_steps,
    )
    run_cfg = MagicConfig(
        run_path=run_path,
        query=QuerySetConfig(aggregation="none"),
        queries_per_backward=queries_per_backward,
        grad_accum_steps=grad_accum_steps,
        save_mode=save_mode,
    )
    run_cfg.query.prompt_column = "input_ids"
    stream.requires_grad = True
    return compute_per_query_magic_scores(
        trainer,
        ckpts,
        stream,
        fwd_state,
        model,
        query_ds,
        num_query_docs=len(query_ds),
        run_cfg=run_cfg,
        world_size=1,
        global_rank=0,
        padding=Padding(),
    )


@pytest.mark.parametrize("grad_accum_steps", [1, 2])
@pytest.mark.parametrize("save_mode", ["sqrt", "log"])
def test_shared_backward_matches_one_query_at_a_time(
    tmp_path, grad_accum_steps, save_mode
):
    """Queries sharing a backward pass get the scores of separate passes."""
    separate = _scores_by_group(tmp_path / "one", 1, grad_accum_steps, save_mode)
    # Groups of two and one: both a shared pass and a lone query.
    shared = _scores_by_group(tmp_path / "two", 2, grad_accum_steps, save_mode)
    assert not torch.allclose(separate[:, 0], separate[:, 1])
    torch.testing.assert_close(shared, separate, atol=1e-7, rtol=1e-5)


def test_backward_state_round_trips_for_several_queries(tmp_path):
    """Resume files hold every query's state; one-query files load as before."""
    model = _model()
    trainer, fwd_state = Trainer.initialize(model, torchopt.adamw(1e-4))
    opt = [
        torch.randn_like(b)
        for b in tree_iter(fwd_state.opt_state)
        if isinstance(b, torch.Tensor) and b.is_floating_point()
    ]
    states = [
        BackwardState(
            {k: torch.randn_like(v) for k, v in fwd_state.params.items()},
            [o * (i + 1) for o in opt],
            torch.randn(4),
        )
        for i in range(2)
    ]
    ckpt_dir = tmp_path / "ckpts"
    (ckpt_dir / "step_0.ckpt").mkdir(parents=True)
    (ckpt_dir / "step_0.ckpt" / ".metadata").touch()
    ckpt_list = [(0, str(ckpt_dir / "step_0.ckpt"))]

    path = str(tmp_path / "state.pt")
    trainer.save_backward_state(states, path, 0, 3)
    loaded, _, expected_idx, last_idx = trainer.load_backward_state(
        path, ckpt_list, "cpu", main=True
    )
    assert (len(loaded), expected_idx, last_idx) == (2, 0, 3)
    for a, b in zip(loaded, states):
        assert all(
            torch.equal(a.param_grads[k], b.param_grads[k]) for k in a.param_grads
        )
        assert all(torch.equal(x, y) for x, y in zip(a.opt_grads, b.opt_grads))
        assert torch.equal(a.weight_grads, b.weight_grads)

    # The single-state layout written before several queries could share a pass.
    one = states[0]
    torch.save(
        {
            "expected_idx": 0,
            "last_idx": 3,
            "param_grads": one.param_grads,
            "opt_grads": one.opt_grads,
            "weight_grads": one.weight_grads,
        },
        path,
    )
    loaded, *_ = trainer.load_backward_state(path, ckpt_list, "cpu", main=True)
    assert len(loaded) == 1
    assert torch.equal(loaded[0].weight_grads, one.weight_grads)
