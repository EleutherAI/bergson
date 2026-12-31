import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from ml_dtypes import bfloat16
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

from bergson.cli.commands import Build
from bergson.collection import collect_gradients
from bergson.collector.collector import CollectorComputer
from bergson.collector.gradient_collectors import GradientCollector
from bergson.collector.in_memory_collector import InMemoryCollector
from bergson.config import (
    IndexConfig,
    InversionConfig,
    PreprocessConfig,
    ScoreConfig,
)
from bergson.config.config_io import save_run_config
from bergson.data import (
    column_offsets,
    compute_num_token_grads,
    create_index,
    create_token_index,
    load_scores,
)
from bergson.gradients import GradientProcessor, OuterProductGradients
from bergson.hessians.apply_hessian import EkfacApplicator, EkfacConfig
from bergson.hessians.preconditioner import (
    DensePreconditioner,
    FactoredPreconditioner,
    load_preconditioner,
)
from bergson.hessians.sharded_computation import shard_bounds
from bergson.score import scorer as scorer_module
from bergson.score.score import (
    _make_split_hessian,
    create_scorer,
    get_query_grads,
    score_dataset,
)
from bergson.score.score_writer import (
    InMemorySequenceScoreWriter,
    MemmapSequenceScoreWriter,
    save_sequence_scores,
)
from bergson.score.scorer import Scorer, low_rank_query
from bergson.utils.utils import (
    get_gradient_dtype,
    tensor_to_numpy,
)

from .warm_workers import run_bergson


def _h_inv(path, device, power):
    """The dense inverse-Hessian matrices for a saved processor at ``path``."""
    pre = load_preconditioner(str(path), power=power, device=device)
    assert isinstance(pre, DensePreconditioner)
    return pre.h_inv


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_large_gradients_query(tmp_path: Path, dataset):
    if torch.cuda.get_device_properties(0).total_memory < 11 * 2**30:
        pytest.skip("Unprojected pythia-1.4b gradients need about 9 GB of GPU memory")

    # Create index for uncompressed gradients from a large model.
    config = AutoConfig.from_pretrained(
        "EleutherAI/pythia-1.4b", trust_remote_code=True
    )
    with torch.device("meta"):  # Only the gradient shapes are needed
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32)

    collector = GradientCollector(
        model.base_model, data=dataset, cfg=IndexConfig(run_path=str(tmp_path))
    )
    grad_sizes = {name: math.prod(s) for name, s in collector.shapes().items()}

    dataset.save_to_disk(str(tmp_path / "query_ds" / "data.hf"))
    create_index(
        tmp_path / "query_ds",
        num_grads=len(dataset),
        grad_sizes=grad_sizes,
        dtype=np.float16,
    )

    result = run_bergson(
        "score",
        "test_score_e2e",
        "--projection_dim",
        "0",
        "--query_path",
        str(tmp_path / "query_ds"),
        "--model",
        "EleutherAI/pythia-1.4b",
        "--dataset",
        "NeelNanda/pile-10k",
        "--split",
        "train[:8]",
        "--truncation",
        "--token_batch_size",
        "256",
        "--nproc_per_node",
        "1",
        # Half precision halves the memory, not the number of gradient elements
        "--index_cfg.precision",
        "fp16",
        "--score_cfg.precision",
        "fp16",
        cwd=tmp_path,
    )

    assert result.returncode == 0
    assert (
        "error" not in result.stderr.lower()
    ), f"Error found in stderr: {result.stderr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_score(tmp_path: Path, model, dataset):
    model = model.cuda()
    processor = GradientProcessor(projection_dim=16)

    # Step 1: Reduce query gradients using InMemoryCollector
    reduce_index_cfg = IndexConfig(
        run_path=str(tmp_path / "reduce"), token_batch_size=1024
    )
    reduce_index_cfg.partial_run_path.mkdir(parents=True, exist_ok=True)

    query_collector = InMemoryCollector(
        model=model.base_model,
        data=dataset,
        cfg=reduce_index_cfg,
        processor=processor,
        preprocess_cfg=PreprocessConfig(aggregation="mean"),
    )

    computer = CollectorComputer(
        model=model,
        data=dataset,
        collector=query_collector,
        cfg=reduce_index_cfg,
    )
    computer.run_with_collector_hooks(desc="Reducing query gradients")

    query_grads = query_collector.gradients
    modules = list(query_collector.shapes().keys())

    # Step 2: Score using InMemoryCollector with scorer
    score_dtype = get_gradient_dtype(model)
    score_writer = InMemorySequenceScoreWriter(len(dataset), 1, dtype=score_dtype)
    scorer = Scorer(
        query_grads=query_grads,
        modules=modules,
        writer=score_writer,
        device=torch.device("cuda:0"),
        dtype=score_dtype,
    )

    index_processor = GradientProcessor(projection_dim=16)
    index_cfg = IndexConfig(run_path=str(tmp_path / "index"), token_batch_size=1024)
    index_cfg.partial_run_path.mkdir(parents=True, exist_ok=True)

    index_collector = InMemoryCollector(
        model=model.base_model,
        data=dataset,
        cfg=index_cfg,
        processor=index_processor,
        scorer=scorer,
    )

    computer = CollectorComputer(
        model=model,
        data=dataset,
        collector=index_collector,
        cfg=index_cfg,
    )
    computer.run_with_collector_hooks(desc="Scoring")

    scores = index_collector.scores
    assert scores is not None
    assert scores.shape == (len(dataset), 1)
    assert torch.isfinite(scores).all()
    assert not torch.allclose(scores, torch.zeros_like(scores))


def test_memmap_score_writer_bfloat16(tmp_path: Path):
    """MemmapSequenceScoreWriter writes and reads bfloat16."""
    num_items = 10
    num_scores = 3

    writer = MemmapSequenceScoreWriter(
        tmp_path, num_items, num_scores, dtype=torch.bfloat16
    )

    # Create some test scores in bfloat16
    scores_batch1 = torch.tensor(
        [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]], dtype=torch.bfloat16
    )
    scores_batch2 = torch.tensor(
        [[7.5, 8.5, 9.5], [10.5, 11.5, 12.5], [13.5, 14.5, 15.5]],
        dtype=torch.bfloat16,
    )

    # Write scores
    writer([0, 1], scores_batch1)
    writer([5, 6, 7], scores_batch2)
    writer.flush()

    # Verify the files exist
    assert (tmp_path / "scores.bin").exists()
    assert (tmp_path / "info.json").exists()

    # Read back and verify
    with open(tmp_path / "info.json", "r") as f:
        info = json.load(f)

    assert info["num_items"] == num_items
    assert info["num_scores"] == num_scores
    assert "bfloat16" in info["dtype"]["formats"][0]

    # Check written flags
    assert writer.scores["written_0"][0]
    assert writer.scores["written_0"][1]
    assert not writer.scores["written_0"][2]  # Not written
    assert writer.scores["written_0"][5]
    assert writer.scores["written_0"][6]
    assert writer.scores["written_0"][7]

    # Check score values (convert back to compare)
    expected_batch1 = tensor_to_numpy(scores_batch1)
    expected_batch2 = tensor_to_numpy(scores_batch2)

    np.testing.assert_array_equal(
        writer.scores["score_0"][[0, 1]].view(bfloat16), expected_batch1[:, 0]
    )
    np.testing.assert_array_equal(
        writer.scores["score_1"][[0, 1]].view(bfloat16), expected_batch1[:, 1]
    )
    np.testing.assert_array_equal(
        writer.scores["score_2"][[0, 1]].view(bfloat16), expected_batch1[:, 2]
    )

    np.testing.assert_array_equal(
        writer.scores["score_0"][[5, 6, 7]].view(bfloat16), expected_batch2[:, 0]
    )


def test_load_scores_loss_signed_bfloat16(tmp_path: Path):
    """A bf16 per-document store must be readable back.

    ``torch.from_numpy`` cannot ingest ``ml_dtypes.bfloat16`` directly, so the
    per-document branch has to cast the way the per-token one does.
    """
    from bergson.data import load_scores_loss_signed

    writer = MemmapSequenceScoreWriter(tmp_path, 4, 1, dtype=torch.bfloat16)
    writer([0, 1, 2, 3], torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
    writer.flush()

    scores, multi_query = load_scores_loss_signed(str(tmp_path))
    assert not multi_query
    assert scores.dtype == torch.float32
    np.testing.assert_array_equal(scores.squeeze(-1).numpy(), [1.0, 2.0, 3.0, 4.0])


def test_save_sequence_scores_bfloat16_roundtrip(tmp_path: Path):
    """``save_sequence_scores`` must accept a bf16 array read out of another
    store, which is what SOURCE's ``reduce_scores`` feeds it."""
    src = tmp_path / "src"
    writer = MemmapSequenceScoreWriter(src, 4, 1, dtype=torch.bfloat16)
    writer([0, 1, 2, 3], torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
    writer.flush()

    dst = tmp_path / "dst"
    save_sequence_scores(dst, load_scores(src)[:], dtype=torch.bfloat16)

    got = np.asarray(load_scores(dst)[:], dtype=np.float64).ravel()
    np.testing.assert_array_equal(got, [1.0, 2.0, 3.0, 4.0])


def test_save_sequence_scores_overwrites_existing_store(tmp_path: Path):
    """A one-shot save into a pre-existing directory must fully replace it.

    Covers a shrinking ``num_scores`` and a dtype change, both of which change
    the on-disk itemsize.
    """
    # num_scores 2 -> 1 (itemsize shrinks)
    path = tmp_path / "shrink"
    save_sequence_scores(path, np.arange(100, 110, dtype=np.float32).reshape(5, 2))
    save_sequence_scores(path, np.array([1.0, 2.0, 3.0], dtype=np.float32))

    with (path / "info.json").open() as f:
        assert json.load(f)["num_scores"] == 1
    np.testing.assert_array_equal(load_scores(path)[:].ravel(), [1.0, 2.0, 3.0])

    # dtype fp32 -> bf16 (element width changes)
    path = tmp_path / "retype"
    save_sequence_scores(path, np.arange(50, 54, dtype=np.float32), dtype=torch.float32)
    save_sequence_scores(
        path, np.arange(50, 54, dtype=np.float32), dtype=torch.bfloat16
    )
    got = np.asarray(load_scores(path)[:], dtype=np.float64).ravel()
    np.testing.assert_array_equal(got, [50.0, 51.0, 52.0, 53.0])


def test_memmap_sequence_writer_resume_preserves_existing(tmp_path: Path):
    """The streaming writer must still resume into an existing store: the
    ``overwrite`` default must not disturb the ``query_batch_size`` path,
    which reopens the same directory to fill in remaining query columns."""
    writer = MemmapSequenceScoreWriter(tmp_path, 3, 2, dtype=torch.float32)
    writer([0, 1, 2], torch.tensor([[1.0], [2.0], [3.0]]), query_offset=0)
    writer.flush()

    resumed = MemmapSequenceScoreWriter(tmp_path, 3, 2, dtype=torch.float32)
    assert not load_scores(tmp_path).is_written()  # column 1 still missing
    resumed([0, 1, 2], torch.tensor([[4.0], [5.0], [6.0]]), query_offset=1)
    resumed.flush()

    scores = load_scores(tmp_path)
    assert scores.is_written()
    np.testing.assert_array_equal(scores[:], [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])


@pytest.mark.parametrize("unit_normalize", [False, True])
def test_streaming_scorer_matches_batch_scoring(unit_normalize):
    """Scoring each module as it arrives matches scoring the whole batch."""
    torch.manual_seed(0)
    queries = {"a": torch.randn(3, 10), "b": torch.randn(3, 6)}
    grads = {"a": torch.randn(4, 10), "b": torch.randn(4, 6)}

    def make_scorer():
        return Scorer(
            query_grads=queries,
            modules=list(queries),
            writer=InMemorySequenceScoreWriter(4, 3),
            device=torch.device("cpu"),
            dtype=torch.float32,
            unit_normalize=unit_normalize,
        )

    streaming = make_scorer()
    for name, g in grads.items():
        streaming.accumulate(name, g)
    streaming(list(range(4)), {})

    batch = make_scorer()
    batch(list(range(4)), grads)
    torch.testing.assert_close(streaming.writer.scores, batch.writer.scores)


def test_scorer_split_hessians(tmp_path: Path):
    """Split preconditioning applies H^(-1/2) to both query and index grads,
    then unit normalizes."""
    torch.manual_seed(0)
    modules = ["mod_a"]
    query_grads = {"mod_a": torch.randn(1, 4)}
    index_grads = {"mod_a": torch.randn(2, 4)}

    # Save a processor with H = 2*I
    proc = GradientProcessor(hessians={"mod_a": torch.eye(4) * 2.0})
    hess_path = tmp_path / "hessian"
    proc.save(hess_path)

    # Load H^(-1/2) for split preconditioning
    h_inv_sqrt = _h_inv(hess_path, torch.device("cpu"), -0.5)

    # Precondition query and build index_transform
    preconditioned_query = {m: query_grads[m] @ h_inv_sqrt[m] for m in modules}

    index_transform = _make_split_hessian(
        h_inv_sqrt, modules, torch.device("cpu"), torch.float32
    )

    # Score with split preconditioning (unit_normalize=True)
    scorer_hess_norm = Scorer(
        query_grads=preconditioned_query,
        modules=modules,
        writer=InMemorySequenceScoreWriter(2, 1, dtype=torch.float32),
        device=torch.device("cpu"),
        dtype=torch.float32,
        unit_normalize=True,
        index_transform=index_transform,
    )
    scores_hess_norm = scorer_hess_norm.score(index_grads)

    # Score with unit_normalize=True but no hessian
    scorer_norm = Scorer(
        query_grads=query_grads,
        modules=modules,
        writer=InMemorySequenceScoreWriter(2, 1, dtype=torch.float32),
        device=torch.device("cpu"),
        dtype=torch.float32,
        unit_normalize=True,
    )
    scores_norm = scorer_norm.score(index_grads)

    # Score with one-sided preconditioning (query only, no index_transform)
    h_inv = _h_inv(hess_path, torch.device("cpu"), -1)
    one_sided_query = {m: query_grads[m] @ h_inv[m] for m in modules}
    scorer_inner_products = Scorer(
        query_grads=one_sided_query,
        modules=modules,
        writer=InMemorySequenceScoreWriter(2, 1, dtype=torch.float32),
        device=torch.device("cpu"),
        dtype=torch.float32,
        unit_normalize=False,
    )
    scores_inner_products = scorer_inner_products.score(index_grads)

    # Split preconditioning should differ from both:
    # - unit_normalize without hessian (hessian changes the space)
    # - one-sided preconditioning (different power and normalization)
    assert not torch.allclose(scores_hess_norm, scores_norm)
    assert not torch.allclose(scores_hess_norm, scores_inner_products)

    # Verify split math: H^(-1/2) applied to both sides + unit normalize
    h = h_inv_sqrt["mod_a"]
    q = query_grads["mod_a"] @ h  # preconditioned query
    g = index_grads["mod_a"] @ h  # preconditioned index
    g = g / g.norm(dim=1, keepdim=True)  # unit normalize
    expected = g @ q.T
    assert torch.allclose(scores_hess_norm, expected, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_precondition_at_build_not_double_applied(tmp_path: Path, model, dataset):
    """Preconditioning a query at build, then scoring, must not re-apply it.

    A query preconditioned at build (its saved ``preprocess_cfg`` carries
    ``hessian_path``) and a raw query preconditioned at score time must produce
    identical query gradients in the Scorer. If the build-time preconditioning
    were re-applied at score, the build path would be ``H^-2`` vs ``H^-1`` —
    differing by orders of magnitude, not rounding.
    """
    model = model.cuda()
    device = torch.device("cuda:0")
    dtype = torch.float32

    # Fit an autocorrelation Hessian on the data.
    hess_cfg = IndexConfig(run_path=str(tmp_path / "hessian"), token_batch_size=1024)
    hess_cfg.partial_run_path.mkdir(parents=True, exist_ok=True)
    hess_proc = GradientProcessor(projection_dim=16)
    CollectorComputer(
        model=model,
        data=dataset,
        collector=InMemoryCollector(
            model=model.base_model,
            data=dataset,
            cfg=hess_cfg,
            processor=hess_proc,
            skip_hessians=False,
        ),
        cfg=hess_cfg,
    ).run_with_collector_hooks(desc="Fit Hessian")
    hess_proc.save(hess_cfg.partial_run_path)
    hessian_path = str(hess_cfg.partial_run_path)

    def build_query(name: str, preprocess_cfg: PreprocessConfig) -> Path:
        cfg = IndexConfig(run_path=str(tmp_path / name), token_batch_size=1024)
        cfg.partial_run_path.mkdir(parents=True, exist_ok=True)
        # Persist preprocess_cfg the way the CLI's Build command does, so score
        # can tell whether the query was already preconditioned at build.
        save_run_config(Build(cfg, preprocess_cfg), cfg.partial_run_path)
        collect_gradients(
            model=model,
            data=dataset,
            processor=GradientProcessor(projection_dim=16),
            cfg=cfg,
            preprocess_cfg=preprocess_cfg,
        )
        return cfg.partial_run_path

    # One-sided (no unit_normalize): H^-1 applied to the query only.
    query_precond = build_query(
        "q_precond", PreprocessConfig(hessian_path=hessian_path)
    )
    query_raw = build_query("q_raw", PreprocessConfig())

    def scored_query_grads(
        query_path: Path, tag: str, score_hessian: str | None
    ) -> torch.Tensor:
        scorer = create_scorer(
            path=tmp_path / f"scores_{tag}",
            data=dataset,
            score_cfg=ScoreConfig(query_path=str(query_path)),
            preprocess_cfg=PreprocessConfig(hessian_path=score_hessian),
            device=device,
            dtype=dtype,
        )
        # Concatenate the per-module dict into [total_dim, n_queries]
        return torch.cat([scorer.query_grads_t[m] for m in scorer.modules], dim=0)

    # Preconditioned once at build (guard skips re-apply) vs once at score
    # (guard applies); plus the un-preconditioned query as a non-triviality check.
    from_build = scored_query_grads(query_precond, "precond", hessian_path)
    from_score = scored_query_grads(query_raw, "raw", hessian_path)
    no_precond = scored_query_grads(query_raw, "vanilla", None)

    # H^-1 must actually change the query — otherwise the test is vacuous.
    assert not torch.allclose(
        from_score, no_precond, atol=1e-3
    ), "preconditioning is a no-op here; the equality check would be vacuous"
    assert torch.allclose(
        from_build, from_score, atol=1e-3, rtol=1e-3
    ), "build-time vs score-time preconditioning differ — query was applied twice"


def _write_factored_hessian(
    path: Path, modules: dict[str, tuple[int, int]], num_shards: int = 1, seed: int = 0
) -> None:
    """Write a synthetic factored (EKFAC) Hessian to ``path``.

    Mirrors the on-disk layout of :mod:`bergson.hessians.eigenvectors` that
    :class:`FactoredPreconditioner` reads: ``eigen_activation_sharded`` (Q_A
    ``[I, I]``), ``eigen_gradient_sharded`` (Q_G ``[O, O]``), and
    ``eigenvalue_sharded`` (λ grid ``[O, I]``), plus the ``factor_eig_a``/
    ``factor_eig_g`` vectors used by factored-Tikhonov.

    Also writes ``eigenvalue_correction_sharded``, the EK-FAC-corrected grid a
    Hessian fit with ``HessianConfig.ev_correction=True`` carries. It is
    deliberately different from the K-FAC grid so tests can tell which one a
    preconditioner actually used.
    """
    g = torch.Generator().manual_seed(seed)
    subdirs = [
        "eigen_activation_sharded",
        "eigen_gradient_sharded",
        "eigenvalue_sharded",
        "eigenvalue_correction_sharded",
        "factor_eig_a",
        "factor_eig_g",
    ]
    per_shard: dict[str, list[dict[str, torch.Tensor]]] = {
        sub: [{} for _ in range(num_shards)] for sub in subdirs
    }
    for name, (o, i) in modules.items():
        q_a = torch.randn(i, i, generator=g)
        q_g = torch.randn(o, o, generator=g)
        lam_a = torch.rand(i, generator=g) + 0.1
        lam_g = torch.rand(o, generator=g) + 0.1
        grid = torch.outer(lam_g, lam_a)  # [O, I]
        # Corrected (EK-FAC) eigenvalues: a distinct positive grid.
        corrected = grid * (1.0 + 4.0 * torch.rand(o, i, generator=g))
        for r in range(num_shards):
            ia, ib = shard_bounds(i, r, num_shards)
            oa, ob = shard_bounds(o, r, num_shards)
            per_shard["eigen_activation_sharded"][r][name] = q_a[ia:ib].contiguous()
            per_shard["eigen_gradient_sharded"][r][name] = q_g[oa:ob].contiguous()
            per_shard["eigenvalue_sharded"][r][name] = grid[oa:ob].contiguous()
            per_shard["eigenvalue_correction_sharded"][r][name] = corrected[
                oa:ob
            ].contiguous()
            per_shard["factor_eig_g"][r][name] = lam_g[oa:ob].contiguous()
            per_shard["factor_eig_a"][r][name] = lam_a.contiguous()  # replicated

    for sub, shards in per_shard.items():
        d = path / sub
        d.mkdir(parents=True, exist_ok=True)
        for r in range(num_shards):
            save_file(shards[r], str(d / f"shard_{r}.safetensors"))


def _write_query_index(
    path: Path,
    grads: dict[str, torch.Tensor],
    preprocess_cfg: PreprocessConfig,
    num_grads: int,
) -> Path:
    """Write a query gradient index (+ its preprocess_cfg) the way reduce would."""
    path.mkdir(parents=True, exist_ok=True)
    grad_sizes = {name: g.shape[1] for name, g in grads.items()}
    index = create_index(
        path, num_grads=num_grads, grad_sizes=grad_sizes, dtype=np.float32
    )
    for name, (lo, hi) in column_offsets(grad_sizes).items():
        index[:, lo:hi] = grads[name].numpy()
    index.flush()
    # Persist preprocess_cfg like the CLI does, so get_query_grads can tell
    # whether the query was already preconditioned upstream (e.g. at reduce).
    save_run_config(Build(IndexConfig(run_path=str(path)), preprocess_cfg), path)
    return path


def test_get_query_grads_token_index(tmp_path: Path):
    """get_query_grads must derive module ordering from grad_sizes for a
    per-token query index, which has no top-level "dtype" field in
    info.json."""
    grad_sizes = {"mod_a": 4, "mod_b": 3}
    num_token_grads = np.array([2, 1], dtype=np.int64)
    path = tmp_path / "token_query"
    buffer, offsets = create_token_index(
        path,
        num_token_grads=num_token_grads,
        grad_sizes=grad_sizes,
        dtype=np.float32,
    )
    total_tokens = int(offsets[-1])
    rng = np.random.default_rng(0)
    expected = rng.standard_normal((total_tokens, 7)).astype(np.float32)
    buffer[:] = expected
    buffer.flush()
    save_run_config(Build(IndexConfig(run_path=str(path)), PreprocessConfig()), path)

    score_cfg = ScoreConfig(query_path=str(path))
    grads, preprocess_cfg = get_query_grads(score_cfg)

    assert set(grads) == set(grad_sizes)
    np.testing.assert_array_equal(grads["mod_a"].numpy(), expected[:, :4])
    np.testing.assert_array_equal(grads["mod_b"].numpy(), expected[:, 4:])
    assert score_cfg.modules == list(grad_sizes)
    assert preprocess_cfg == PreprocessConfig()


def test_score_factored_hessian_query_preconditioning(tmp_path: Path, dataset):
    """A factored (EKFAC) hessian preconditions the query in create_scorer, once.

    Preconditioning recorded at reduce time (query's saved preprocess_cfg carries
    a hessian_path) and preconditioning applied at score time must yield identical
    query gradients — and both must differ from the raw query.
    """
    device = torch.device("cpu")
    dtype = torch.float32
    modules = {"mod_a": (4, 6), "mod_b": (5, 3)}  # (O, I)
    grad_sizes = {m: o * i for m, (o, i) in modules.items()}
    num_q = 3

    hessian_path = str(tmp_path / "hessian")
    _write_factored_hessian(Path(hessian_path), modules)

    rng = torch.Generator().manual_seed(0)
    raw = {m: torch.randn(num_q, s, generator=rng) for m, s in grad_sizes.items()}

    # One-sided H^-1 applied to the query, as a reduce step would have written.
    pre = FactoredPreconditioner.from_path(
        hessian_path, inversion_cfg=InversionConfig(), power=-1.0, device="cpu"
    )
    precond = pre.apply({k: v.clone() for k, v in raw.items()})

    q_precond = _write_query_index(
        tmp_path / "q_precond",
        precond,
        PreprocessConfig(hessian_path=hessian_path),
        num_q,
    )
    q_raw = _write_query_index(tmp_path / "q_raw", raw, PreprocessConfig(), num_q)

    def scored_query_grads(query_path: Path, tag: str, score_hessian) -> torch.Tensor:
        scorer = create_scorer(
            path=tmp_path / f"scores_{tag}",
            data=dataset,
            score_cfg=ScoreConfig(query_path=str(query_path)),
            preprocess_cfg=PreprocessConfig(hessian_path=score_hessian),
            device=device,
            dtype=dtype,
        )
        # Concatenate the per-module dict into [total_dim, n_queries]
        return torch.cat([scorer.query_grads_t[m] for m in scorer.modules], dim=0)

    from_reduce = scored_query_grads(q_precond, "precond", hessian_path)
    from_score = scored_query_grads(q_raw, "raw", hessian_path)
    no_precond = scored_query_grads(q_raw, "vanilla", None)

    assert not torch.allclose(
        from_score, no_precond, atol=1e-4
    ), "factored preconditioning is a no-op here; the equality check is vacuous"
    assert torch.allclose(
        from_reduce, from_score, atol=1e-4, rtol=1e-4
    ), "reduce-time vs score-time factored preconditioning differ"


def test_score_uses_ev_correction(tmp_path: Path, dataset):
    """Regression: ``score`` must honour ``PreprocessConfig.ev_correction``.

    ``score.create_scorer`` used to call ``load_preconditioner`` without
    ``ev_correction``, so an EK-FAC Hessian fit with corrected eigenvalues was
    silently scored with the plain K-FAC eigenvalues.
    """
    device = torch.device("cpu")
    dtype = torch.float32
    modules = {"mod_a": (4, 6), "mod_b": (5, 3)}  # (O, I)
    grad_sizes = {m: o * i for m, (o, i) in modules.items()}
    num_q = 3

    hessian_path = str(tmp_path / "hessian")
    _write_factored_hessian(Path(hessian_path), modules)

    rng = torch.Generator().manual_seed(2)
    raw = {m: torch.randn(num_q, s, generator=rng) for m, s in grad_sizes.items()}
    q_raw = _write_query_index(tmp_path / "q_raw", raw, PreprocessConfig(), num_q)

    def scored_query_grads(tag: str, ev_correction: bool) -> torch.Tensor:
        scorer = create_scorer(
            path=tmp_path / f"scores_{tag}",
            data=dataset,
            score_cfg=ScoreConfig(query_path=str(q_raw)),
            preprocess_cfg=PreprocessConfig(
                hessian_path=hessian_path, ev_correction=ev_correction
            ),
            device=device,
            dtype=dtype,
        )
        return torch.cat([scorer.query_grads_t[m] for m in scorer.modules], dim=0)

    corrected = scored_query_grads("corrected", True)
    uncorrected = scored_query_grads("uncorrected", False)

    # The two eigenvalue grids differ, so the preconditioned queries must too —
    # otherwise the check below would be vacuous.
    assert not torch.allclose(corrected, uncorrected, atol=1e-4), (
        "corrected and uncorrected eigenvalues give the same result; "
        "the synthetic Hessian makes this test vacuous"
    )

    # ev_correction=True must match the corrected preconditioner exactly.
    ref_pre = FactoredPreconditioner.from_path(
        hessian_path,
        inversion_cfg=InversionConfig(),
        power=-1.0,
        ev_correction=True,
        device="cpu",
    )
    ref = ref_pre.apply({k: v.clone() for k, v in raw.items()})
    expected = torch.cat(
        [ref[m].T.contiguous() for m in sorted(grad_sizes)], dim=0
    ).float()
    assert torch.allclose(
        corrected, expected, atol=1e-4, rtol=1e-4
    ), "score ignored ev_correction: plain K-FAC eigenvalues were used"


def test_score_factored_hessian_index_transform(tmp_path: Path, dataset):
    """In split mode a factored hessian yields the H^-1/2 index transform.

    ``create_scorer`` must route the index-side transform through the factored
    ``apply`` (not identity, not the dense matmul path).
    """
    device = torch.device("cpu")
    dtype = torch.float32
    modules = {"mod_a": (4, 6), "mod_b": (5, 3)}
    grad_sizes = {m: o * i for m, (o, i) in modules.items()}
    num_q = 3

    hessian_path = str(tmp_path / "hessian")
    _write_factored_hessian(Path(hessian_path), modules)

    rng = torch.Generator().manual_seed(1)
    raw = {m: torch.randn(num_q, s, generator=rng) for m, s in grad_sizes.items()}
    q_raw = _write_query_index(tmp_path / "q_raw", raw, PreprocessConfig(), num_q)

    scorer = create_scorer(
        path=tmp_path / "scores",
        data=dataset,
        score_cfg=ScoreConfig(query_path=str(q_raw)),
        preprocess_cfg=PreprocessConfig(hessian_path=hessian_path, unit_normalize=True),
        device=device,
        dtype=dtype,
    )

    # Reference: the split factor H^-1/2 applied directly.
    half = FactoredPreconditioner.from_path(
        hessian_path, inversion_cfg=InversionConfig(), power=-0.5, device="cpu"
    )
    batch = {m: torch.randn(2, s, generator=rng) for m, s in grad_sizes.items()}
    got = scorer.index_transform({k: v.clone() for k, v in batch.items()})
    ref = half.apply({k: v.clone() for k, v in batch.items()})

    for m in grad_sizes:
        assert torch.allclose(
            got[m].cpu(), ref[m].cpu(), atol=1e-5
        ), f"factored index transform disagrees with H^-1/2 on {m}"
    assert not torch.allclose(
        got["mod_a"].cpu(), batch["mod_a"], atol=1e-4
    ), "index transform is the identity — factored branch was not selected"


def test_score_factored_hessian_rejects_projection(tmp_path: Path):
    """Scoring a projected index against a factored hessian fails fast."""
    modules = {"mod_a": (4, 6)}
    hessian_path = str(tmp_path / "hessian")
    _write_factored_hessian(Path(hessian_path), modules)

    index_cfg = IndexConfig(run_path=str(tmp_path / "out"), projection_dim=16)
    with pytest.raises(ValueError, match="projection_dim=0"):
        score_dataset(
            index_cfg,
            ScoreConfig(query_path=str(tmp_path / "q")),
            PreprocessConfig(hessian_path=hessian_path),
        )


def test_score_factored_hessian_rejects_projection_with_unit_normalize(
    tmp_path: Path,
):
    """Kronecker-factored hessian + projection + unit_normalize (cosine
    similarity) together fail fast, with a message naming the actual cause."""
    modules = {"mod_a": (4, 6)}
    hessian_path = str(tmp_path / "hessian")
    _write_factored_hessian(Path(hessian_path), modules)

    index_cfg = IndexConfig(run_path=str(tmp_path / "out"), projection_dim=16)
    with pytest.raises(ValueError, match="unit_normalize=True"):
        score_dataset(
            index_cfg,
            ScoreConfig(query_path=str(tmp_path / "q")),
            PreprocessConfig(hessian_path=hessian_path, unit_normalize=True),
        )


def test_score_nearest_sequence_writer(tmp_path: Path, dataset):
    """score='nearest' must run end to end and store a single column.

    The reduced scores used to come back 1-D ([batch]), so every
    ``ScoreWriter.__call__`` raised ``IndexError: tuple index out of range``
    on ``scores.shape[1]``, and ``create_scorer`` sized the writer at
    ``num_queries`` columns even though 'nearest' produces one.
    """
    grad_sizes = {"mod_a": 4, "mod_b": 3}
    num_q = 5
    rng = torch.Generator().manual_seed(0)
    raw = {m: torch.randn(num_q, s, generator=rng) for m, s in grad_sizes.items()}
    q_path = _write_query_index(tmp_path / "q", raw, PreprocessConfig(), num_q)

    scorer = create_scorer(
        path=tmp_path / "scores",
        data=dataset,
        score_cfg=ScoreConfig(query_path=str(q_path), score="nearest"),
        preprocess_cfg=PreprocessConfig(),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert scorer.writer.num_scores == 1, "nearest writer must have one column"

    batch = {
        m: torch.randn(len(dataset), s, generator=rng) for m, s in grad_sizes.items()
    }
    reduced = scorer.score({k: v.clone() for k, v in batch.items()})
    assert reduced.shape == (
        len(dataset),
        1,
    ), f"expected [batch, 1], got {reduced.shape}"

    scorer(list(range(len(dataset))), {k: v.clone() for k, v in batch.items()})
    scorer.writer.flush()

    full = (
        torch.cat([batch[m] for m in scorer.modules], dim=1)
        @ torch.cat([raw[m] for m in scorer.modules], dim=1).T
    )
    expected = full.max(dim=-1).values
    got = torch.from_numpy(np.asarray(scorer.writer.scores["score_0"]).copy())
    torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)
    assert np.asarray(scorer.writer.scores["written_0"]).all()

    with open(tmp_path / "scores" / "info.json") as f:
        assert json.load(f)["num_scores"] == 1


def test_score_nearest_token_writer(tmp_path: Path, dataset):
    """The per-token writer path must work with score='nearest' too."""
    grad_sizes = {"mod_a": 4}
    num_q = 3
    rng = torch.Generator().manual_seed(1)
    raw = {m: torch.randn(num_q, s, generator=rng) for m, s in grad_sizes.items()}
    q_path = _write_query_index(tmp_path / "q", raw, PreprocessConfig(), num_q)

    scorer = create_scorer(
        path=tmp_path / "scores",
        data=dataset,
        score_cfg=ScoreConfig(query_path=str(q_path), score="nearest"),
        preprocess_cfg=PreprocessConfig(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        attribute_tokens=True,
    )
    assert scorer.writer.num_scores == 1

    num_token_grads = compute_num_token_grads(dataset)
    total = int(num_token_grads.sum())
    batch = {m: torch.randn(total, s, generator=rng) for m, s in grad_sizes.items()}

    scorer(list(range(len(dataset))), {k: v.clone() for k, v in batch.items()})
    scorer.writer.flush()

    expected = (batch["mod_a"] @ raw["mod_a"].T).max(dim=-1).values
    got = torch.from_numpy(np.asarray(scorer.writer.scores["score_0"]).copy())
    torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)


def test_in_memory_collector_streams_to_scorer(tmp_path: Path, model, dataset):
    """Scoring during collection, one module at a time, matches scoring the
    collected gradients."""
    cfg = IndexConfig(run_path=str(tmp_path / "run"))
    cfg.partial_run_path.mkdir(parents=True)

    def collect(scorer=None) -> InMemoryCollector:
        collector = InMemoryCollector(
            model=model.base_model,
            data=dataset,
            cfg=cfg,
            processor=GradientProcessor(),
            scorer=scorer,
        )
        CollectorComputer(
            model, dataset, collector=collector, cfg=cfg
        ).run_with_collector_hooks()
        return collector

    gradients = collect().gradients
    torch.manual_seed(0)
    queries = {m: torch.randn(2, g.shape[1]) for m, g in gradients.items()}

    def make_scorer(writer) -> Scorer:
        return Scorer(
            query_grads=queries,
            modules=list(queries),
            writer=writer,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    writer = InMemorySequenceScoreWriter(len(dataset), 2)
    scorer = make_scorer(writer)
    streamed = []
    accumulate = scorer.accumulate
    scorer.accumulate = lambda name, g: streamed.append(name) or accumulate(name, g)
    collect(scorer)
    assert set(streamed) == set(queries)

    torch.testing.assert_close(writer.scores, make_scorer(writer).score(gradients))


@pytest.mark.parametrize("kind", ["dense", "example", "bias", "experts"])
def test_low_rank_scores_match_full_queries(kind):
    """Scoring with a query's factors equals scoring with their product."""
    O, W = 6, 5
    names = ["a", "b"]
    factors = {m: (torch.randn(3, O, 2), torch.randn(3, 2, W)) for m in names}
    full = {m: (left @ right).flatten(1) for m, (left, right) in factors.items()}

    g, a = torch.randn(7, O), torch.randn(7, W)
    if kind == "example":
        g, a = torch.randn(7, 9, O), torch.randn(7, 9, W)
    grads = OuterProductGradients(g=g, a=a)
    if kind == "bias":
        a[:, -1] = 0
        grads.bias, grads.bias_col = torch.randn(7, O), torch.eye(W)[-1]

    def score(**kwargs):
        writer = InMemorySequenceScoreWriter(7, 3)
        scorer = Scorer(
            full,
            names,
            writer,
            torch.device("cpu"),
            torch.float32,
            **kwargs,
        )
        dense = grads.materialize().flatten(1)
        if kind == "experts":
            scorer.accumulate_modules(names, torch.stack([dense, 2 * dense]))
        else:
            for name in names:
                scorer.accumulate(name, dense if kind == "dense" else grads)
        scorer(list(range(7)), {})
        return writer.scores

    torch.testing.assert_close(
        score(query_low_rank=factors), score(), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("shape", [(11, 7), (7, 11), (7, 7)])
@pytest.mark.parametrize("unit_normalize", [True, False])
def test_single_document_low_rank_experts(shape, unit_normalize, monkeypatch):
    """Score both expert projections without reconstructing dense queries."""
    o, i = shape
    names = ["a", "b"]
    grads = torch.randn(2, 1, o * i)
    factors = {
        m: low_rank_query(torch.randn(5, o * i), shape, 3, full_svd=True) for m in names
    }
    full = torch.stack([(l @ r).flatten(1) for l, r in factors.values()])
    expected = (grads @ full.mT).sum(0)
    if unit_normalize:
        expected /= grads.norm()

    writer = InMemorySequenceScoreWriter(1, 5)
    scorer = Scorer(
        {},
        names,
        writer,
        torch.device("cpu"),
        torch.float32,
        query_low_rank=factors,
        unit_normalize=unit_normalize,
    )

    def no_rebuild(*args, **kwargs):
        pytest.fail("Rebuilt the dense query matrices")

    monkeypatch.setattr(torch, "bmm", no_rebuild)
    scorer.accumulate_modules(names, grads)
    scorer([0], {})
    torch.testing.assert_close(writer.scores, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("shape", [(11, 7), (7, 11)])
@pytest.mark.parametrize(
    "limit, rows, rebuild", [(0, 1, True), (3, 2, False), (3, 3, False), (3, 4, True)]
)
def test_direct_low_rank_batch_limit(shape, limit, rows, rebuild, monkeypatch):
    """Rebuild the query matrices only above the per-worker batch limit."""
    monkeypatch.setattr(scorer_module, "MAX_DIRECT_LOW_RANK_BATCH_SIZE", limit)
    size = math.prod(shape)
    left, right = low_rank_query(torch.randn(5, size), shape, 3, full_svd=True)
    grads = torch.randn(rows, size)
    expected = grads @ (left @ right).flatten(1).T

    with patch.object(torch, "bmm", wraps=torch.bmm) as bmm:
        scores = scorer_module._low_rank_dot(grads, left, right)
    assert any(call.args[0] is left for call in bmm.call_args_list) == rebuild
    torch.testing.assert_close(scores, expected, rtol=1e-5, atol=1e-5)


def test_ekfac_queries_are_cut_to_query_rank(tmp_path, dataset):
    """Including queries that were preconditioned in an earlier step."""
    modules = {"wide": (12, 10), "narrow": (3, 10)}
    hessian = tmp_path / "hessian"
    _write_factored_hessian(hessian, modules)
    grads = {name: torch.randn(2, o * i) for name, (o, i) in modules.items()}
    query = _write_query_index(tmp_path / "query", grads, PreprocessConfig(), 2)
    applied = tmp_path / "applied"
    cfg = EkfacConfig(str(hessian), str(query), str(applied), ev_correction=False)
    EkfacApplicator(cfg, inversion_cfg=InversionConfig()).compute_ivhp_sharded()

    def scorer(rank: int | None):
        return create_scorer(
            tmp_path / f"scores_{rank}",
            dataset,
            ScoreConfig(query_path=str(applied), query_rank=rank, query_full_svd=True),
            PreprocessConfig(),
            torch.device("cpu"),
            torch.float32,
        )

    full, cut = scorer(None), scorer(4)
    assert full.query_low_rank.keys() == set()
    assert cut.query_low_rank.keys() == {"wide"}
    assert cut.query_grads_t.keys() == {"narrow"}
    left, right = cut.query_low_rank["wide"]
    U, S, Vh = torch.linalg.svd(full.query_grads_t["wide"].T.view(2, 12, 10))
    best = (U[..., :4] * S[:, None, :4]) @ Vh[:, :4]
    torch.testing.assert_close(left @ right, best, rtol=1e-4, atol=1e-4)
