from dataclasses import replace

import numpy as np
import pytest
import torch
from datasets import Dataset
from torch import Tensor
from torch.func import functional_call, jacrev
from transformers import GPT2Config, GPT2LMHeadModel

from bergson.config import (
    AstraConfig,
    DataConfig,
    DistributedConfig,
    HessianConfig,
    HessianPipelineConfig,
    IndexConfig,
    InversionConfig,
    PreprocessConfig,
    QuerySetConfig,
    ScoreConfig,
)
from bergson.data import create_index, load_gradients
from bergson.hessians.astra import Astra, AstraPaths, GaussNewtonProduct
from bergson.hessians.pipeline import (
    _astra_index_cfg,
    hessian_pipeline,
    run_astra,
)
from bergson.utils.logger import get_logger

requires_multi_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires at least 2 CUDA devices",
)
requires_four_gpus = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 4,
    reason="Requires at least 4 CUDA devices",
)


@pytest.mark.parametrize("loss_reduction", [None, "mean"])
def test_gauss_newton_product_matches_explicit_jacobian(loss_reduction):
    """``H v`` equals ``J^T (diag(p) - p p^T) J v`` built from the full Jacobian,
    in the query index's ``[O, I + 1]`` layout of HF Conv1D layers."""
    torch.manual_seed(0)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=11,
            n_positions=8,
            n_embd=8,
            n_layer=1,
            n_head=2,
            attn_implementation="eager",
        )
    ).double()
    model.eval().requires_grad_(False)
    data = Dataset.from_dict({"input_ids": torch.randint(11, (6, 5)).tolist()})
    names = ["h.0.attn.c_proj", "h.0.mlp.c_fc"]
    product = GaussNewtonProduct(
        model, data, IndexConfig(run_path="", include_bias=True), names, loss_reduction
    )
    sizes = {"h.0.attn.c_proj": 8 * 9, "h.0.mlp.c_fc": 32 * 9}
    v = {n: torch.randn(s, dtype=torch.float64) for n, s in sizes.items()}
    indices = [1, 4]

    def logits(flat):
        params, start = {}, 0
        for n in names:
            params.update(product._to_params(n, flat[start : start + sizes[n]]))
            start += sizes[n]
        x = torch.tensor(data[indices]["input_ids"])
        return functional_call(model, params, (x,)).logits[:, :-1]

    params = dict(model.named_parameters())
    theta = torch.cat([product._to_flat(n, params) for n in names])
    jac = jacrev(logits)(theta).flatten(0, 1)
    probs = torch.softmax(logits(theta), -1).flatten(0, 1)
    out_hessian = torch.diag_embed(probs) - probs[:, :, None] * probs[:, None, :]
    expected = torch.einsum("tvp,tvw,twq->pq", jac, out_hessian, jac) @ torch.cat(
        list(v.values())
    )
    expected /= len(indices) * (4 if loss_reduction == "mean" else 1)

    actual = product(v, indices)
    torch.testing.assert_close(torch.cat([actual[n] for n in names]), expected)

    product.micro_batch_size = 1
    chunked = product(v, indices)
    torch.testing.assert_close(torch.cat([chunked[n] for n in names]), expected)


class _Identity:
    def apply(self, r):
        return r


def test_cg_reaches_the_damped_solution():
    """On the full batch, ``cg`` converges to ``(H + D)^-1 q``."""
    torch.manual_seed(0)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=11,
            n_positions=8,
            n_embd=8,
            n_layer=1,
            n_head=2,
            attn_implementation="eager",
        )
    ).double()
    model.eval().requires_grad_(False)
    data = Dataset.from_dict({"input_ids": torch.randint(11, (6, 5)).tolist()})
    names = ["h.0.attn.c_proj", "h.0.mlp.c_fc"]
    sizes = {"h.0.attn.c_proj": 8 * 8, "h.0.mlp.c_fc": 32 * 8}
    hvp = GaussNewtonProduct(model, data, IndexConfig(run_path=""), names)
    docs = list(range(len(data)))

    def dense(v: Tensor) -> dict[str, Tensor]:
        out, start = {}, 0
        for n in names:
            out[n] = v[start : start + sizes[n]]
            start += sizes[n]
        return out

    dim = sum(sizes.values())
    h = torch.stack(
        [torch.cat(list(hvp(dense(e), docs).values())) for e in torch.eye(dim).double()]
    )
    damping = h.diagonal().mean().item()

    astra = Astra.__new__(Astra)
    astra.cfg = AstraConfig(num_steps=60, batch_size=len(data), solver="cg")
    astra.names, astra.hvp, astra.num_docs = names, hvp, len(data)
    astra.damping = {n: damping for n in names}
    astra.preconditioner = _Identity()
    astra.logger = get_logger("Astra")

    q = torch.randn(dim, dtype=torch.float64)
    expected = torch.linalg.solve(h + damping * torch.eye(dim), q)
    x = astra.refine(dense(q), dense(torch.zeros(dim, dtype=torch.float64)), 0)
    actual = torch.cat([x[n] for n in names])
    assert (actual - expected).norm() / expected.norm() < 1e-6


def _tiny_astra(
    cfg: AstraConfig, checkpoint_path: str | None = None, damping: float = 0.1
):
    """An Astra on a one-layer GPT-2 with an identity preconditioner, and a
    query for it."""
    torch.manual_seed(0)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=11,
            n_positions=8,
            n_embd=8,
            n_layer=1,
            n_head=2,
            attn_implementation="eager",
        )
    ).double()
    model.eval().requires_grad_(False)
    data = Dataset.from_dict({"input_ids": torch.randint(11, (6, 5)).tolist()})
    names = ["h.0.attn.c_proj", "h.0.mlp.c_fc"]
    astra = Astra.__new__(Astra)
    astra.cfg = cfg
    astra.paths = AstraPaths("query", "init", "hessian", "run", checkpoint_path)
    astra.names, astra.num_docs = names, len(data)
    astra.hvp = GaussNewtonProduct(model, data, IndexConfig(run_path=""), names)
    astra.damping = {n: damping for n in names}
    astra.preconditioner = _Identity()
    astra.logger = get_logger("Astra")
    astra.device = astra.store_device = "cpu"
    sizes = {"h.0.attn.c_proj": 8 * 8, "h.0.mlp.c_fc": 32 * 8}
    q = {n: torch.randn(sizes[n], dtype=torch.float64) for n in names}
    return astra, q


def _zeros(q: dict[str, Tensor]) -> dict[str, Tensor]:
    return {n: torch.zeros_like(v) for n, v in q.items()}


@pytest.mark.parametrize("solver", ["sgd", "cg"])
def test_solve_resumes_from_saved_state(tmp_path, solver):
    """A solve stopped at a save and rerun ends where an unbroken solve does."""
    cfg = AstraConfig(
        num_steps=12, solver=solver, batch_size=3, lr=0.05, lr_decay_interval=5
    )
    astra, q = _tiny_astra(cfg)
    expected = astra.refine(q, _zeros(q), 0)

    saving = replace(cfg, checkpoint_interval=4)
    astra, q = _tiny_astra(replace(saving, num_steps=8), str(tmp_path))
    astra.refine(q, _zeros(q), 0)
    assert torch.load(tmp_path / "query_0.pt")["step"] == 8

    # A rerun that stops at the save returns the saved solution without a step
    astra, q = _tiny_astra(replace(saving, num_steps=8), str(tmp_path))
    stopped = astra.refine(q, _zeros(q), 0)

    astra, q = _tiny_astra(saving, str(tmp_path))
    actual = astra.refine(q, _zeros(q), 0)
    for n in q:
        torch.testing.assert_close(actual[n], expected[n], rtol=0, atol=0)
        assert not torch.equal(stopped[n], expected[n])


def test_solve_ignores_state_saved_with_other_settings(tmp_path):
    cfg = AstraConfig(num_steps=6, batch_size=3, lr=0.05, checkpoint_interval=3)
    astra, q = _tiny_astra(cfg, str(tmp_path))
    astra.refine(q, _zeros(q), 0)

    astra, q = _tiny_astra(replace(cfg, lr=0.01), str(tmp_path))
    assert astra._load_state(0) is None


@pytest.mark.parametrize("solver", ["sgd", "cg"])
def test_solve_stops_once_the_objective_stalls(solver):
    """On a well-conditioned problem the solve stops early, close to where an
    unbroken solve ends."""
    cfg = AstraConfig(num_steps=100, solver=solver, batch_size=6, lr=0.05, momentum=0.0)
    stopping = replace(cfg, early_stop_window=10, early_stop_tol=1e-4)
    astra, q = _tiny_astra(stopping, damping=10.0)
    calls = []
    hvp = astra.hvp
    astra.hvp = lambda v, indices: calls.append(1) or hvp(v, indices)
    stopped = astra.refine(q, _zeros(q), 0)
    assert 20 <= len(calls) < cfg.num_steps

    astra, q = _tiny_astra(cfg, damping=10.0)
    full = astra.refine(q, _zeros(q), 0)
    num = sum((stopped[n] - full[n]).norm() ** 2 for n in q) ** 0.5
    den = sum(full[n].norm() ** 2 for n in q) ** 0.5
    assert num / den < 1e-3


def test_cg_preconditions_one_module_at_a_time():
    """CG preconditions one module at a time (matching SGD) so ``factors_on_cpu``
    never materializes a full preconditioned vector on the GPU."""
    call_sizes: list[int] = []

    class _TrackingPreconditioner:
        def apply(self, grads: dict[str, Tensor]) -> dict[str, Tensor]:
            call_sizes.append(len(grads))
            return grads

    cfg = AstraConfig(num_steps=5, solver="cg", batch_size=6, factors_on_cpu=True)
    astra, q = _tiny_astra(cfg, damping=1.0)
    astra.preconditioner = _TrackingPreconditioner()
    out = astra.refine(q, _zeros(q), 0)
    assert call_sizes and all(sz == 1 for sz in call_sizes)
    assert len(call_sizes) >= len(astra.names) * 2
    assert all(torch.isfinite(v).all() for v in out.values())


@pytest.mark.parametrize("solver", ["sgd", "cg"])
def test_run_refines_a_float32_index_on_the_cpu(tmp_path, solver):
    """The solvers update a solution in place after reading it from a float32
    index onto the CPU, where it would otherwise share the read-only file's
    memory."""
    cfg = AstraConfig(num_steps=2, solver=solver, batch_size=3, lr=0.05)
    astra, q = _tiny_astra(cfg)
    sizes = {n: v.numel() for n, v in q.items()}
    flat = torch.cat(list(q.values())).float().numpy()
    for name in ("query", "init", "run"):
        index = create_index(tmp_path / name, 1, sizes, np.float32)
        index[0] = flat
        index.flush()
    astra.paths = AstraPaths(*(str(tmp_path / n) for n in ("query", "init", "", "run")))
    astra.run(range(1))
    assert not np.array_equal(load_gradients(tmp_path / "run")[0], flat)


@pytest.fixture(scope="module")
def kfac_run(tmp_path_factory):
    """Queries and their K-FAC solutions for Pythia-14m, fitted in this
    process."""
    root = tmp_path_factory.mktemp("astra_fsdp")
    ids = torch.randint(10, 1000, (32, 64), generator=torch.Generator().manual_seed(0))
    Dataset.from_dict({"input_ids": ids.tolist()}).save_to_disk(str(root / "data"))
    index_cfg = IndexConfig(
        run_path=str(root / "run"),
        model="EleutherAI/pythia-14m",
        data=DataConfig(dataset=str(root / "data")),
        token_batch_size=256,
        precision="fp32",
        distributed=DistributedConfig(nproc_per_node=1),
    )
    hessian_cfg = HessianConfig(method="kfac", ev_correction=True)
    hessian_pipeline(
        index_cfg,
        hessian_cfg,
        ScoreConfig(batch_size=256),
        PreprocessConfig(),
        HessianPipelineConfig(
            query=QuerySetConfig(
                dataset=str(root / "data"), split="train[:4]", aggregation="none"
            ),
        ),
    )
    return index_cfg, hessian_cfg


@pytest.fixture(scope="module")
def solve(kfac_run):
    """Refine the queries once per solver, way of sharing the documents, factor
    placement and model placement: in this process, or on two ranks under FSDP
    or ``share_documents``; with the factors on the GPU or the CPU; with each
    ASTRA process's model on one GPU or loaded over ``gpus_per_process``."""
    index_cfg, hessian_cfg = kfac_run
    run, cache = index_cfg.run_path, {}

    def refine(
        solver: str, sharing: str | None, on_cpu: bool, gpus_per_process: int = 1
    ) -> Tensor:
        key = (solver, sharing, on_cpu, gpus_per_process)
        if key not in cache:
            out = f"{run}/astra_" + "_".join(str(k) for k in key)
            cfg = index_cfg
            if sharing:
                cfg = replace(
                    cfg,
                    fsdp=sharing == "fsdp",
                    distributed=DistributedConfig(nproc_per_node=2),
                )
            astra_cfg = AstraConfig(
                num_steps=4,
                solver=solver,
                batch_size=5,
                micro_batch_size=2,
                lr=1e-4,
                factors_on_cpu=on_cpu,
                share_documents=sharing == "share_documents",
                gpus_per_process=gpus_per_process,
            )
            run_astra(
                cfg,
                f"{run}/query",
                f"{run}/kfac_query",
                out,
                f"{run}/hessian/kfac",
                InversionConfig(),
                astra_cfg,
                hessian_cfg.ev_correction,
            )
            cache[key] = torch.from_numpy(load_gradients(out).astype("float32"))
        return cache[key]

    init = torch.from_numpy(load_gradients(f"{run}/kfac_query").astype("float32"))
    return refine, init


@requires_multi_gpu
@pytest.mark.parametrize("solver", ["sgd", "cg"])
@pytest.mark.parametrize("sharing", ["fsdp", "share_documents"])
def test_astra_sharing_documents_matches_unshared(solve, solver, sharing):
    """Two ranks that refine every query together, each taking an uneven share
    of a 5-document batch and preconditioning a share of the modules, reach the
    solutions of one process."""
    refine, init = solve
    unshared, shared = refine(solver, None, False), refine(solver, sharing, False)
    moved = (unshared - init).norm()
    assert moved > 0
    # The ranks sum the documents in another order, which moves a product
    # about as much as changing its micro-batch size does
    assert (shared - unshared).norm() < 1e-2 * moved


@requires_four_gpus
@pytest.mark.parametrize("solver", ["sgd", "cg"])
@pytest.mark.parametrize(
    "sharing,gpus_per_process",
    [(None, 4), (None, 2), ("share_documents", 2), ("fsdp", 2)],
)
def test_astra_gpus_per_process_matches_one_gpu(
    solve, solver, sharing, gpus_per_process
):
    """ASTRA processes of several GPUs each, which split the queries or share
    the documents, reach the solutions of one process on one GPU, also when FSDP
    is set for the other steps."""
    refine, init = solve
    one_gpu = refine(solver, None, False)
    several = refine(solver, sharing, False, gpus_per_process)
    moved = (one_gpu - init).norm()
    assert moved > 0
    assert (several - one_gpu).norm() < 1e-2 * moved


def test_astra_gpus_per_process_sets_the_process_count(monkeypatch):
    """With ``gpus_per_process`` above 1 the ASTRA step sizes its own process
    count from the visible GPUs and drops FSDP."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    index_cfg = IndexConfig(
        run_path="", fsdp=True, distributed=DistributedConfig(nproc_per_node=8)
    )
    assert _astra_index_cfg(index_cfg, AstraConfig()) is index_cfg
    cfg = _astra_index_cfg(index_cfg, AstraConfig(gpus_per_process=4))
    assert (cfg.fsdp, cfg.distributed.nproc_per_node) == (False, 2)
    with pytest.raises(ValueError, match="gpus_per_process"):
        _astra_index_cfg(index_cfg, AstraConfig(gpus_per_process=3))


def test_astra_gpus_per_process_refuses_fsdp():
    with pytest.raises(ValueError, match="gpus_per_process"):
        Astra(
            AstraPaths("query", "init", "hessian", "run"),
            IndexConfig(run_path="", fsdp=True),
            InversionConfig(),
            AstraConfig(gpus_per_process=2),
            ev_correction=False,
            device="cpu",
        )


@requires_multi_gpu
@pytest.mark.parametrize("solver", ["sgd", "cg"])
@pytest.mark.parametrize("sharing", [None, "fsdp", "share_documents"])
def test_astra_factors_on_cpu_matches_gpu_factors(solve, solver, sharing):
    """Holding the factors in CPU memory doesn't change the solutions."""
    refine, init = solve
    on_gpu, on_cpu = refine(solver, sharing, False), refine(solver, sharing, True)
    moved = (on_gpu - init).norm()
    assert moved > 0
    assert (on_cpu - on_gpu).norm() < 1e-5 * moved
