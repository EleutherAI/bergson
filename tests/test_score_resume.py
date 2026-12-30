"""An interrupted scoring run resumes to the same scores as an uninterrupted one."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
from datasets import Dataset, load_from_disk
from transformers import AutoModelForCausalLM

from bergson.config import DataConfig, IndexConfig, PreprocessConfig, ScoreConfig
from bergson.data import load_scores
from bergson.score.score import _batches_to_score, score_dataset
from bergson.score.score_writer import MemmapSequenceScoreWriter, MemmapTokenScoreWriter
from tests.test_output_influence import _query
from tests.test_span_attribution import MODEL, _disk_dataset


def _score(run_path: Path, dataset: str, query: Path, resume=False, **kwargs):
    score_kwargs = {
        key: kwargs.pop(key)
        for key in ("token_influence", "query_batch_size")
        if key in kwargs
    }
    cfg = IndexConfig(run_path=str(run_path), model=MODEL, max_batch_size=1, **kwargs)
    cfg.data.dataset = dataset
    cfg.distributed.nproc_per_node = 1
    score_cfg = ScoreConfig(query_path=str(query), resume=resume, **score_kwargs)
    score_dataset(cfg, score_cfg, PreprocessConfig())


def _record_writes(monkeypatch, crash_after: int | None = None) -> list:
    """Record the documents each write covers, raising after ``crash_after``."""
    written = []
    for writer in (MemmapSequenceScoreWriter, MemmapTokenScoreWriter):
        write = writer.__call__

        def wrapped(self, indices, scores, query_offset=0, write=write):
            if len(written) == crash_after:
                raise KeyboardInterrupt
            write(self, indices, scores, query_offset)
            written.append((query_offset, *indices))

        monkeypatch.setattr(writer, "__call__", wrapped)
    return written


@pytest.fixture
def inputs(tmp_path: Path):
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    dataset = _disk_dataset(tmp_path)
    return dataset, _query(tmp_path, model, dataset, num_queries=2)


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"query_batch_size": 1},
        {"attribute_tokens": True, "token_influence": "gradient"},
        {"token_influence": "output"},
        {"span": True, "token_influence": "output"},
    ],
    ids=["documents", "query-batches", "tokens", "output", "output-spans"],
)
def test_resumed_scores_match(tmp_path: Path, inputs, monkeypatch, settings):
    def run(name, resume=False):
        kwargs = dict(settings)
        if kwargs.pop("span", False):
            kwargs["data"] = DataConfig(span_column="span_starts")
        _score(tmp_path / name, *inputs, resume=resume, **kwargs)

    with monkeypatch.context() as patch:
        full_writes = _record_writes(patch)
        run("full")
    crash_after = len(full_writes) - 2
    with monkeypatch.context() as patch:
        first = _record_writes(patch, crash_after)
        with pytest.raises(KeyboardInterrupt):
            run("resumed")
    assert not (tmp_path / "resumed").exists()
    with monkeypatch.context() as patch:
        second = _record_writes(patch)
        run("resumed", resume=True)

    assert len(first) == crash_after
    assert sorted(first + second) == sorted(full_writes)

    full, resumed = load_scores(tmp_path / "full"), load_scores(tmp_path / "resumed")
    assert resumed.is_written()
    np.testing.assert_allclose(resumed[:], full[:], rtol=1e-5, atol=1e-6)
    losses = [
        np.array(load_from_disk(tmp_path / n / "data.hf")["loss"])
        for n in ("full", "resumed")
    ]
    np.testing.assert_allclose(losses[1], losses[0], rtol=1e-6)
    names = [{p.name for p in (tmp_path / n).iterdir()} for n in ("full", "resumed")]
    assert names[0] == names[1]


def test_resume_rejects_other_settings(tmp_path: Path, inputs, monkeypatch):
    with monkeypatch.context() as patch:
        _record_writes(patch, crash_after=1)
        with pytest.raises(KeyboardInterrupt):
            _score(tmp_path / "scores", *inputs)
    with pytest.raises(ValueError, match="IndexConfig.loss_reduction changed"):
        _score(tmp_path / "scores", *inputs, resume=True, loss_reduction="mean")


@pytest.mark.parametrize("unscored", [[], [3], [0, 2, 5], list(range(6))])
def test_ranks_split_the_unscored_documents_evenly(monkeypatch, unscored):
    """Including when batches of one document leave a number of them that the
    ranks can't share equally."""
    ds = Dataset.from_dict({"length": [9, 8, 7, 6, 5, 4]})
    cfg = IndexConfig(run_path="unused", max_batch_size=1)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    shares = []
    for rank in range(2):
        monkeypatch.setattr(dist, "get_rank", lambda rank=rank: rank)
        shares.append(_batches_to_score(ds, cfg, np.array(unscored, dtype=int)))
    assert len(shares[0]) == len(shares[1]) == max(1, (len(unscored) + 1) // 2)
    assert set(unscored) <= {
        doc for share in shares for batch in share for doc in batch
    }
