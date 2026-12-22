"""Tests for the per-step score plot a MAGIC run writes beside its scores."""

from typing import Literal

import numpy as np
import pytest
import torch
from datasets import Dataset

from bergson.config.config import DataConfig, QuerySetConfig
from bergson.data import load_scores_loss_signed
from bergson.magic.cli import attach_doc_ids_if_missing, shuffled_epochs, worker
from bergson.magic.config import MagicConfig
from bergson.magic.score_plot import (
    first_step_of_rows,
    per_step_level,
    plot_score_trajectory,
    score_rows_by_step,
)


def _docs(num_docs: int, seq_len: int = 6) -> Dataset:
    """One document per row, the way run_magic hands it to worker()."""
    ids = [
        [(d * seq_len + t) % 50 + 1 for t in range(seq_len)] for d in range(num_docs)
    ]
    return attach_doc_ids_if_missing(
        Dataset.from_dict(
            {"input_ids": ids, "labels": ids, "length": [seq_len] * num_docs}
        )
    )


def test_steps_follow_training_order_not_document_order(tmp_path):
    """Scores are stored by doc id, so each step reads the rows of the
    documents it trained on, wherever the shuffle put them."""
    batch_size, num_docs = 4, 16
    stream = _docs(num_docs).shuffle(seed=3)
    trained = np.asarray(stream["doc_ids"])[:, 0]
    assert (trained != np.arange(num_docs)).any()

    # Level 10**step for the documents trained at each step.
    scores = np.zeros((num_docs, 2))
    for step in range(num_docs // batch_size):
        scores[trained[step * batch_size : (step + 1) * batch_size]] = 10.0**step
    scores[trained[:batch_size]] = 0.0  # a step the backward left with no score

    step_rows = score_rows_by_step(stream, batch_size, num_docs, "doc_ids")
    for step, rows in enumerate(step_rows):
        assert set(rows) == set(trained[step * batch_size : (step + 1) * batch_size])

    level = per_step_level(scores, step_rows)
    assert np.isnan(level[0])
    np.testing.assert_allclose(level[1:], [1.0, 2.0, 3.0], atol=1e-9)

    for lrs in (None, [1e-4, 2e-4, 1e-4, 5e-5]):
        out = plot_score_trajectory(
            scores, stream, batch_size, tmp_path / "score_vs_step.png", lrs=lrs
        )
        assert out is not None and out.stat().st_size > 0


def test_padding_and_packed_rows():
    """Padding ids past the score rows are dropped and a packed row maps to
    every document it holds."""
    stream = Dataset.from_dict(
        {"doc_ids": [[0, 0, 1], [1, 2, 2], [3, 3, 3], [4, 4, 4]]}
    )
    step_rows = score_rows_by_step(stream, 2, 4, "doc_ids")
    assert [r.tolist() for r in step_rows] == [[0, 1, 2], [3]]
    np.testing.assert_array_equal(first_step_of_rows(step_rows, 5), [0, 0, 0, 1, -1])


def test_per_epoch_doc_ids_number_each_pass():
    """Epoch e's doc_ids are shifted by e * offset; the order is unchanged."""
    docs = _docs(8)
    plain = shuffled_epochs(docs, seed=0, num_epochs=3)
    shifted = shuffled_epochs(docs, seed=0, num_epochs=3, epoch_doc_offset=8)
    plain_ids = np.asarray(plain["doc_ids"])
    shifted_ids = np.asarray(shifted["doc_ids"])
    np.testing.assert_array_equal(shifted_ids % 8, plain_ids)
    np.testing.assert_array_equal(shifted_ids[:, 0] // 8, np.repeat([0, 1, 2], 8))
    assert plain["input_ids"] == shifted["input_ids"]


def _run(
    tmp_path,
    per_epoch_scores,
    num_docs,
    num_epochs,
    batch_size,
    aggregation: Literal["mean", "none"] = "mean",
):
    seq_len = 6
    stream = shuffled_epochs(
        _docs(num_docs, seq_len),
        seed=1,
        num_epochs=num_epochs,
        epoch_doc_offset=num_docs if per_epoch_scores else 0,
    )
    cfg = MagicConfig(
        run_path=str(tmp_path),
        model="EleutherAI/pythia-14m",
        data=DataConfig(dataset="unused"),
        query=QuerySetConfig(dataset="unused", aggregation=aggregation),
        batch_size=batch_size,
        num_epochs=num_epochs,
        per_epoch_scores=per_epoch_scores,
        skip_validation=True,
    )
    total_docs = num_docs * num_epochs if per_epoch_scores else num_docs
    worker(0, 0, 1, stream, _docs(2, seq_len), total_docs, 2, cfg)
    return stream


@pytest.mark.parametrize("aggregation", ["mean", "none"])
def test_per_epoch_scores_sum_to_document_scores(tmp_path, aggregation):
    """Each epoch's pass gets its own score, they sum to the usual
    per-document scores, and steps.npy records the step of each pass."""
    num_docs, num_epochs, batch_size = 7, 2, 4
    _run(tmp_path / "doc", False, num_docs, num_epochs, batch_size, aggregation)
    stream = _run(
        tmp_path / "epoch", True, num_docs, num_epochs, batch_size, aggregation
    )
    num_scores = 1 if aggregation == "mean" else 2

    doc, _ = load_scores_loss_signed(str(tmp_path / "doc" / "scores"))
    summed, _ = load_scores_loss_signed(str(tmp_path / "epoch" / "scores"))
    per_epoch, _ = load_scores_loss_signed(str(tmp_path / "epoch" / "epoch_scores"))

    assert per_epoch.shape == (num_docs * num_epochs, num_scores)
    assert (per_epoch != 0).all()
    torch.testing.assert_close(summed, doc, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        per_epoch.reshape(num_epochs, num_docs, num_scores).sum(0),
        doc,
        atol=1e-6,
        rtol=1e-5,
    )

    # A summed score mixes epochs, so only the per-epoch run is plotted.
    assert not (tmp_path / "doc" / "score_vs_step.png").exists()
    assert (tmp_path / "epoch" / "score_vs_step.png").stat().st_size > 0

    # 14 passes, padded to 16, in batches of 4: row r trained at step r // 4.
    steps = np.load(tmp_path / "epoch" / "epoch_scores" / "steps.npy")
    expected = np.empty(num_docs * num_epochs, dtype=np.int64)
    expected[np.asarray(stream["doc_ids"])[:, 0]] = np.arange(len(stream)) // batch_size
    np.testing.assert_array_equal(steps, expected)


@pytest.mark.parametrize(
    "kwargs", [{"attribute_tokens": True}, {"skip_validation": False}]
)
def test_per_epoch_scores_rejects(kwargs):
    with pytest.raises(ValueError):
        MagicConfig(
            run_path="unused",
            data=DataConfig(dataset="unused"),
            query=QuerySetConfig(dataset="unused"),
            per_epoch_scores=True,
            **kwargs,
        )
