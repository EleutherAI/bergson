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
    AstraConfig,
    DataConfig,
    HessianConfig,
    IndexConfig,
    QuerySetConfig,
    ScoreConfig,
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


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"astra": AstraConfig(num_steps=1, batch_size=2)},
        {"token_influence": "gradient"},
        {"token_influence": "output"},
        {"token_influence": "input"},
        {"token_influence": "input_slope"},
    ],
    ids=["example", "astra", "gradient", "output", "input", "input_slope"],
)
def test_source_scores_with_truncated_queries(tmp_path, settings):
    """Scores at a rank are those of queries truncated beforehand."""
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
        attribute_tokens="token_influence" in settings,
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
            **settings,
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
        score_cfg = ScoreConfig(
            token_influence=settings.get("token_influence", "output")
        )
        return load_scores(
            score_per_segment_and_aggregate(index_cfg, query_paths, segments, score_cfg)
        )[:]

    np.testing.assert_allclose(scores, score("cut", truncated), rtol=1e-3, atol=1e-6)
    assert not np.allclose(scores, score("full", queries), rtol=1e-2)


def test_source_rejects_unsupported_token_influence_before_fitting(tmp_path):
    with pytest.raises(ValueError, match="attribute_tokens=False"):
        approx_unrolling_pipeline(
            IndexConfig(run_path=str(tmp_path / "run")),
            HessianConfig(method="kfac", ev_correction=True),
            ApproxUnrollingConfig(
                checkpoints=["checkpoint-10"], segments=1, token_influence="input"
            ),
        )
