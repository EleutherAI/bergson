"""Running an MoE layer's experts in batches must give the sums that hooks on every
expert's projections do."""

import copy
import functools
import os
import socket
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from datasets import Dataset

import bergson.hessians.expert_sums as expert_sums
import bergson.moe.batched_experts as batched_experts
import bergson.moe.expand as expand
import bergson.score.scorer as scorer
from bergson.collector.collector import HookCollectorBase
from bergson.collector.gradient_collectors import GradientCollector
from bergson.config import DataConfig, IndexConfig
from bergson.gradients import GradientProcessor
from bergson.hessians.eigenvectors import LambdaCollector
from bergson.hessians.kfac import CovarianceCollector, add_gram
from bergson.hessians.preconditioner import FactoredPreconditioner
from bergson.moe import expand_moe, expert_layers
from bergson.score.score_writer import ScoreWriter
from bergson.spans import span_gather
from bergson.utils.utils import get_device
from tests.ekfac_tests.test_module_ownership import full_matrices
from tests.test_moe import (
    LIST_PATTERN,
    NUM_LAYERS,
    PATTERN,
    ListExpert,
    build_list_model,
    build_model,
)

FAMILIES = ["gpt_oss", "mixtral", "qwen3_moe", "list"]
RANKS = 3


def network(family: str) -> nn.Module:
    model: Any = build_list_model() if family == "list" else build_model(family)
    expand_moe(model, LIST_PATTERN if family == "list" else PATTERN)
    model.requires_grad_(False)
    embedding = model.embed if family == "list" else model.get_input_embeddings()
    embedding.requires_grad_(True)
    return model.double()


def token_batches(rank: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Batches of padded documents, with other shapes on every rank."""
    generator = torch.Generator().manual_seed(rank)
    batches = []
    for num_docs, seq_len in ((2 + rank, 9), (1, 5 + 3 * rank), (4 - rank, 6)):
        x = torch.randint(0, 64, (num_docs, seq_len), generator=generator)
        lengths = torch.randint(3, seq_len + 1, (num_docs, 1), generator=generator)
        batches.append((x, torch.arange(seq_len) < lengths - 1))
    return batches


def random_eigenvectors(model: nn.Module, include_bias: bool):
    """Random orthonormal activation and gradient eigenvectors of every module."""
    generator = torch.Generator().manual_seed(1)
    vectors_a, vectors_g = {}, {}
    info = HookCollectorBase.discover_targets(model, include_bias=include_bias)
    for name, (_, (o, i), bias) in info.items():
        for vectors, dim in ((vectors_a, i + bias), (vectors_g, o)):
            normal = torch.randn(dim, dim, dtype=torch.float64, generator=generator)
            vectors[name] = torch.linalg.qr(normal)[0].contiguous()
    return vectors_a, vectors_g


def fit(
    rank: int,
    world_size: int,
    port: int,
    out: str,
    family: str,
    local_bytes: float = 0,
    batched: bool = True,
    target_modules: set[str] | None = None,
):
    """Save the covariances, position counts, corrections and input gradients of
    ``world_size`` gloo ranks, or of every rank's batches in one process."""
    os.makedirs(out, exist_ok=True)
    batches = token_batches(rank)
    if world_size > 1:
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://localhost:{port}",
            rank=rank,
            world_size=world_size,
        )
    else:
        batches = [b for r in range(RANKS) for b in token_batches(r)]

    device = get_device(0)
    model = network(family).to(device)
    include_bias = family == "gpt_oss"
    kwargs: dict[str, Any] = dict(
        model=model,
        path=out,
        dtype=torch.float64,
        processor=GradientProcessor(include_bias=include_bias),
        local_bytes=local_bytes,
        target_modules=target_modules,
    )
    for collector in (
        CovarianceCollector(**kwargs),
        LambdaCollector(
            **kwargs, eigenvectors=random_eigenvectors(model, include_bias)
        ),
    ):
        if not batched:
            collector.batch_experts = set
        for x, mask in batches:
            x, mask = x.to(device), mask.to(device)
            with collector.with_batch(mask):
                # The loss reaches the positions that aren't collected too.
                (model(input_ids=x).logits ** 2).sum().backward()
        collector.teardown()
        if isinstance(collector, CovarianceCollector) and rank == 0:
            torch.save(collector.num_positions, os.path.join(out, "num_positions.pt"))
    gradient = next(p.grad for p in model.parameters() if p.grad is not None)
    if world_size > 1:
        dist.all_reduce(gradient)
        dist.destroy_process_group()
    if rank == 0:
        torch.save(gradient.cpu(), os.path.join(out, "gradient.pt"))


def assert_same_fits(expected: Path, actual: Path, world_size: int = 1, **tolerance):
    for sub in (
        "activation_sharded",
        "gradient_sharded",
        "eigenvalue_correction_sharded",
    ):
        want = full_matrices(str(expected / sub), 1)
        got = full_matrices(str(actual / sub), world_size)
        assert want.keys() == got.keys()
        for name in want:
            torch.testing.assert_close(
                got[name], want[name], msg=f"{sub} {name}", **tolerance
            )
    for file in ("num_positions.pt", "gradient.pt"):
        torch.testing.assert_close(
            torch.load(actual / file), torch.load(expected / file), **tolerance
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_batched_experts_match_hooks(tmp_path: Path, monkeypatch, family: str):
    assert len(expert_layers(network(family))) == NUM_LAYERS

    hooks, batched, small = (tmp_path / n for n in ("hooks", "batched", "small"))
    fit(0, 1, 0, str(hooks), family, batched=False)
    fit(0, 1, 0, str(batched), family)
    assert_same_fits(hooks, batched)

    # Corrections kept on the device, and groups of one expert or document
    for module in (batched_experts, expert_sums):
        monkeypatch.setattr(module, "MAX_ELEMENTS", 64)
    fit(0, 1, 0, str(small), family, local_bytes=float("inf"))
    assert_same_fits(hooks, small)


@pytest.mark.parametrize("family", ["gpt_oss", "mixtral"])
def test_grouped_experts_match_padded_ones(tmp_path: Path, monkeypatch, family: str):
    """Fused weights are multiplied without padding, except in fp64 and in the
    backward pass of layers with experts to fit."""
    model = network(family).float()
    weights = expert_layers(model)[0].fused_weights("up")
    if weights is None:
        pytest.skip("torch._grouped_mm is not available")

    module = "tests.ekfac_tests.test_batched_experts.network"
    monkeypatch.setattr(module, lambda _: copy.deepcopy(model))
    padded, grouped, small = (tmp_path / n for n in ("padded", "grouped", "small"))
    # The second layer's experts aren't fitted
    names = HookCollectorBase.discover_targets(model)
    fit_part = functools.partial(
        fit, 0, 1, 0, target_modules={n for n in names if "layers.1.mlp" not in n}
    )
    fit_part(str(grouped), family)
    # Batches of an expert or two
    monkeypatch.setattr(batched_experts, "MAX_ELEMENTS", 1000)
    fit_part(str(small), family)
    monkeypatch.setattr(batched_experts, "can_group", lambda weights: False)
    fit_part(str(padded), family)
    for out in (grouped, small):
        assert_same_fits(padded, out, rtol=1e-4, atol=1e-4)


def test_long_documents_match_hooks(tmp_path: Path, monkeypatch):
    """Documents with more tokens at an expert than its projections are wide have
    their gradients rotated instead of their rows."""
    x = torch.randint(0, 64, (2, 90), generator=torch.Generator().manual_seed(0))
    mask = torch.arange(90) < torch.tensor([[89], [20]])
    module = "tests.ekfac_tests.test_batched_experts.token_batches"
    monkeypatch.setattr(module, lambda rank: [(x, mask)] if rank == 0 else [])
    fit(0, 1, 0, str(tmp_path / "hooks"), "list", batched=False)
    fit(0, 1, 0, str(tmp_path / "batched"), "list")
    assert_same_fits(tmp_path / "hooks", tmp_path / "batched")


# Every module's rows sent to its owner, some modules kept on every rank, and all
@pytest.mark.parametrize("local_bytes", [0, 40_000, float("inf")])
@pytest.mark.parametrize("family", ["gpt_oss", "list"])
def test_batched_experts_match_hooks_across_ranks(
    tmp_path: Path, monkeypatch, family: str, local_bytes: float
):
    # gloo can't send CUDA tensors, and the GPU rounds differently.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    hooks, ranks = tmp_path / "hooks", tmp_path / "ranks"
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    mp.spawn(fit, args=(1, port, str(hooks), family, 0, False), nprocs=1)
    mp.spawn(fit, args=(RANKS, port, str(ranks), family, local_bytes), nprocs=RANKS)
    assert_same_fits(hooks, ranks, RANKS)


class RecordingWriter(ScoreWriter):
    def __init__(self, written: dict[str, torch.Tensor]):
        self.written = written

    def __call__(self, indices, scores, query_offset=0):
        self.written["scores"] = scores

    def flush(self):
        pass


def collect(
    family: str,
    batched: bool,
    scored: bool = False,
    spans: bool = False,
    target_modules: set[str] | None = None,
    preconditioned: bool = False,
    **processor_kwargs,
) -> dict[str, torch.Tensor]:
    """Every module's gradients of a batch of documents or spans, or their scores
    against random queries."""
    model = network(family)
    x, mask = token_batches(0)[1 if target_modules else 0]
    documents = [ids[: int(n) + 1].tolist() for ids, n in zip(x, mask.sum(1))]
    starts = [[0, 1] for _ in documents]
    collector = GradientCollector(
        model=model,
        cfg=IndexConfig(
            run_path="unused",
            data=DataConfig(span_column="starts" if spans else None),
        ),
        data=Dataset.from_dict({"input_ids": documents, "starts": starts}),
        processor=GradientProcessor(**processor_kwargs),
        target_modules=target_modules,
        skip_index=True,
    )
    if not batched:
        collector.batch_experts = set
    if preconditioned:
        include_bias = processor_kwargs.get("include_bias", False)
        vectors = random_eigenvectors(model, include_bias)
        eigen_a, eigen_g = ({n: v.float() for n, v in side.items()} for side in vectors)
        lambdas = {n: torch.rand(len(eigen_g[n]), len(eigen_a[n])) for n in eigen_a}
        collector.projection_preconditioner = FactoredPreconditioner(
            eigen_a, eigen_g, lambdas, power=-0.5, sharded=False
        )

    gathered = None
    if spans:
        batch = {"input_ids": documents, "starts": starts}
        gathered = span_gather(batch, "starts", x.shape[1])
    written = {}
    if scored:
        generator = torch.Generator().manual_seed(2)
        queries = {
            name: torch.randn(5, shape.numel(), generator=generator).double()
            for name, shape in collector.shapes().items()
        }
        collector.scorer = scorer.Scorer(
            queries,
            list(queries),
            RecordingWriter(written),
            torch.device("cpu"),
            torch.float64,
            unit_normalize=True,
        )

    with collector.with_batch(mask, gathered):
        (model(input_ids=x).logits ** 2).sum().backward()
    if scored:
        losses = torch.zeros(len(documents))
        collector.process_batch(list(range(len(documents))), losses=losses)
        return written
    collector._collect_unrouted(len(documents))
    return dict(collector.mod_grads)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(projection_dim=4),
        dict(projection_dim=16, projection_target="global"),
        dict(projection_dim=16, projection_target="global", preconditioned=True),
        dict(scored=True),
        dict(scored=True, projection_dim=4, spans=True),
    ],
    ids=str,
)
@pytest.mark.parametrize("family", ["gpt_oss", "list"])
def test_batched_gradients_match_hooks(monkeypatch, family: str, kwargs: dict):
    kwargs = dict(kwargs, include_bias=family == "gpt_oss")
    # Gradients are preconditioned in fp32.
    tolerance = 1e-4 if "preconditioned" in kwargs else None
    torch.manual_seed(0)
    expected = collect(family, batched=False, **kwargs)
    for max_elements in (batched_experts.MAX_ELEMENTS, 64):
        for module in (batched_experts, expert_sums):
            monkeypatch.setattr(module, "MAX_ELEMENTS", max_elements)
        monkeypatch.setattr(scorer, "STACKED_QUERIES_NUMEL", max_elements)
        if max_elements == 64:
            # The other rotation order, which only longer documents would take
            monkeypatch.setattr(
                expert_sums,
                "rows_first",
                lambda counts, *_: ([False] * len(counts),) * 2,
            )
        torch.manual_seed(0)
        actual = collect(family, batched=True, **kwargs)
        assert actual.keys() == expected.keys()
        for name in expected:
            torch.testing.assert_close(
                actual[name], expected[name], msg=name, rtol=tolerance, atol=tolerance
            )
    assert any(v.any() for v in expected.values())


@pytest.mark.parametrize("scored", [False, True])
def test_experts_without_tokens_have_zero_gradients(monkeypatch, scored: bool):
    name = "layers.0.mixer.experts.0.up_proj"
    routed_pairs = expand.routed_pairs

    def skip_first(*args):
        expert, token, weights = routed_pairs(*args)
        return expert[expert > 0], token[expert > 0], weights[expert > 0]

    monkeypatch.setattr(expand, "routed_pairs", skip_first)
    out = collect("list", batched=True, scored=scored, target_modules={name})
    assert out and not any(v.any() for v in out.values())


def test_part_of_a_layer_can_be_fitted(tmp_path: Path):
    """``module_partitions`` can split a layer's experts between fits."""
    prefix = "layers.0.mixer.experts"
    targets = {f"{prefix}.0.up_proj", f"{prefix}.0.down_proj", f"{prefix}.2.up_proj"}
    for name, batched in (("hooks", False), ("batched", True)):
        out = str(tmp_path / name)
        fit(0, 1, 0, out, "list", batched=batched, target_modules=targets)
    assert_same_fits(tmp_path / "hooks", tmp_path / "batched")


class ScaledExpert(ListExpert):
    def forward(self, x):
        return 2 * super().forward(x)


def test_other_experts_keep_their_hooks(tmp_path: Path):
    """Experts that compute something else are run one at a time, as modules."""
    model: Any = build_list_model()
    expand_moe(model, LIST_PATTERN)
    model.layers[0].mixer.experts[0].__class__ = ScaledExpert
    model.layers[1].mixer.experts[1].__class__ = ScaledExpert
    assert expert_layers(model) == []

    collector = CovarianceCollector(
        model=model, dtype=torch.float32, path=str(tmp_path)
    )
    assert collector.batch_experts() == set()


def test_add_grams_matches_add_gram():
    x = torch.randn(3, 7, 5)
    batched = list(torch.zeros(3, 5, 5))
    expert_sums.add_grams(batched, x, block=2)
    for rows, out in zip(x, batched):
        expected = torch.zeros(5, 5)
        add_gram(expected, rows)
        torch.testing.assert_close(out.triu(), expected.triu())


def test_group_by_size_covers_every_nonzero_size():
    sizes = [0, 100, 3, 90, 1000, 5, 0, 95]
    groups = batched_experts.group_by_size(sizes, max_items=2, max_rows=300)
    assert groups == [([4], 1000), ([1, 7], 100), ([3], 90), ([5, 2], 5)]
