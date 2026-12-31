from pathlib import Path

import numpy as np
import pytest
import torch
from datasets import Dataset
from transformers import GPT2Config, GPT2LMHeadModel

from bergson.approx_unrolling.approx_unrolling_math import (
    score_per_segment_and_aggregate,
)
from bergson.approx_unrolling.pipeline import approx_unrolling_pipeline
from bergson.config import (
    ApproxUnrollingConfig,
    DataConfig,
    HessianConfig,
    IndexConfig,
    QuerySetConfig,
)
from bergson.data import create_index, load_module_gradients, load_scores

EMBD, INNER = 4, 8
# [out, in] of each module's gradient
SHAPES = {
    "h.0.attn.c_attn": (3 * EMBD, EMBD),
    "h.0.attn.c_proj": (EMBD, EMBD),
    "h.0.mlp.c_fc": (INNER, EMBD),
    "h.0.mlp.c_proj": (EMBD, INNER),
}


def _write_truncated(src: Path, dst: Path, rank: int):
    """Write ``src``'s query gradients to ``dst``, each cut to ``rank``."""
    cut = {}
    grads = load_module_gradients(src)
    for name, shape in SHAPES.items():
        mats = torch.from_numpy(np.array(grads[name])).view(-1, *shape)
        U, S, Vh = torch.linalg.svd(mats, full_matrices=False)
        cut[name] = ((U[..., :rank] * S[:, None, :rank]) @ Vh[:, :rank]).flatten(1)
    sizes = {name: grad.shape[1] for name, grad in cut.items()}
    index = create_index(dst, len(grads), sizes, np.float32)
    index[:] = torch.cat(list(cut.values()), dim=1).numpy()
    index.flush()


def test_source_scores_with_truncated_queries(tmp_path):
    config = GPT2Config(
        vocab_size=16, n_positions=8, n_embd=EMBD, n_layer=1, n_head=2, n_inner=INNER
    )
    checkpoints = []
    for step in (10, 20):
        torch.manual_seed(step)
        checkpoints.append(str(tmp_path / f"checkpoint-{step}"))
        GPT2LMHeadModel(config).save_pretrained(checkpoints[-1])
    ids = torch.randint(16, (6, 8), generator=torch.Generator().manual_seed(0))
    data = str(tmp_path / "data")
    Dataset.from_dict({"input_ids": ids.tolist()}).save_to_disk(data)

    index_cfg = IndexConfig(
        run_path=str(tmp_path / "run"),
        model=checkpoints[-1],
        tokenizer="EleutherAI/pythia-14m",
        data=DataConfig(dataset=data),
        precision="fp32",
        token_batch_size=64,
    )
    approx_unrolling_pipeline(
        index_cfg,
        HessianConfig(method="kfac", ev_correction=True),
        ApproxUnrollingConfig(
            checkpoints=checkpoints,
            segments=2,
            lr_list=[0.05, 1.0],
            step_size_list=[10, 10],
            query=QuerySetConfig(dataset=data, split="train[:2]", aggregation="none"),
            query_rank=1,
            query_full_svd=True,
        ),
    )
    scores = load_scores(tmp_path / "run" / "scores")[:]

    queries = [tmp_path / "run" / f"segment_{l}/query_grad_segment" for l in range(2)]
    truncated = [tmp_path / f"truncated_{l}" for l in range(2)]
    for src, dst in zip(queries, truncated):
        _write_truncated(src, dst, rank=1)

    def score(name, query_paths):
        index_cfg.run_path = str(tmp_path / name)
        segments = [[c] for c in checkpoints]
        return load_scores(
            score_per_segment_and_aggregate(index_cfg, query_paths, segments)
        )[:]

    np.testing.assert_allclose(scores, score("cut", truncated), rtol=1e-3, atol=1e-6)
    assert not np.allclose(scores, score("full", queries), rtol=1e-2)


def test_source_query_rank_rejects_attribute_tokens(tmp_path):
    with pytest.raises(ValueError, match="query_rank"):
        approx_unrolling_pipeline(
            IndexConfig(run_path=str(tmp_path / "run"), attribute_tokens=True),
            HessianConfig(method="kfac", ev_correction=True),
            ApproxUnrollingConfig(
                checkpoints=["checkpoint-10"], segments=1, query_rank=32
            ),
        )
