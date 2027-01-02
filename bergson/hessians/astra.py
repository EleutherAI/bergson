"""ASTRA (Wang et al. 2025, https://arxiv.org/abs/2507.14740): refine a
Kronecker-factored approximate Hessian's inverse-Hessian-vector products with
SGD preconditioned by that same inverse."""

import json
import math
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD
import torch.distributed as dist
import torch.nn.functional as F
from datasets import Dataset
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import AutoConfig, AutoModelForCausalLM

from bergson.approx_unrolling.adam_preconditioner import adam_preconditioner
from bergson.config import AstraConfig, IndexConfig, InversionConfig
from bergson.data import column_offsets, load_gradients, pad_and_tensor
from bergson.distributed import init_dist
from bergson.gradients import LayerAdapter
from bergson.hessians.preconditioner import FactoredPreconditioner, factor_shapes
from bergson.utils.forward_ad import NormTangentDtype
from bergson.utils.logger import get_logger
from bergson.utils.utils import get_device, numpy_to_tensor
from bergson.utils.worker_utils import setup_data_pipeline, setup_model_and_peft


@dataclass
class AstraPaths:
    query_path: str
    """Query gradients ``q``."""

    init_path: str | None
    """Solutions ``(P + D)^-1 q`` to start from. Unused with
    ``adam_preconditioner_path``, whose solves compute their own."""

    hessian_path: str
    """Kronecker factors of the preconditioner ``P``."""

    run_path: str
    """An existing index the refined solutions are written to."""

    checkpoint_path: str | None = None
    """Where each query's solver state is saved every ``checkpoint_interval``
    steps."""

    adam_preconditioner_path: str | None = None
    """Adam's ``1 / (sqrt(v_hat) + eps)`` for each module's ``[O, I]`` weights.
    When set, each weight's damping is ``AstraConfig.adam_damping_scale`` over
    it."""


def save_adam_preconditioner(
    index_cfg: IndexConfig, astra_cfg: AstraConfig, hessian_path: str, out_path: str
):
    """Save Adam's ``1 / (sqrt(v_hat) + eps)`` for each module with factors in
    ``hessian_path``, from ``astra_cfg.adam_optimizer_state``."""
    if index_cfg.include_bias:
        raise ValueError("adam_optimizer_state needs include_bias=False.")
    # Maps the state's entries to params when they carry no param_name
    config = AutoConfig.from_pretrained(index_cfg.model, revision=index_cfg.revision)
    with torch.device("meta"):
        reference_model = AutoModelForCausalLM.from_config(config)
    grids = adam_preconditioner(
        [astra_cfg.adam_optimizer_state], hessian_path, reference_model
    )
    save_file(grids, out_path)


class GaussNewtonProduct:
    """Gauss-Newton Hessian-vector products of the training loss, over
    the modules and in the ``[O, I]`` gradient layout of the query index."""

    def __init__(
        self,
        model,
        data: Dataset,
        index_cfg: IndexConfig,
        names: list[str],
        loss_reduction: Literal["mean", "sum"] | None = None,
        micro_batch_size: int = 16,
    ):
        if index_cfg.loss_fn != "ce":
            raise ValueError("ASTRA supports loss_fn='ce' only.")
        if index_cfg.distributed.device_map_auto:
            raise ValueError(
                "ASTRA doesn't support device_map_auto; set gpus_per_process."
            )

        self.model = model
        self.data = data
        self.names = names
        self.mean_reduction = (loss_reduction or index_cfg.loss_reduction) == "mean"
        self.micro_batch_size = micro_batch_size
        self.device = next(model.parameters()).device

        param_names = {id(p): n for n, p in model.named_parameters()}
        self.layers = {n: model.base_model.get_submodule(n) for n in names}
        self.weight_names = {
            n: param_names[id(layer.weight)] for n, layer in self.layers.items()
        }
        self.bias_names = {
            n: param_names[id(layer.bias)]
            for n, layer in self.layers.items()
            if index_cfg.include_bias and layer.bias is not None
        }
        for layer in self.layers.values():
            layer.requires_grad_(True)
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

    def _to_params(self, name: str, v: Tensor) -> dict[str, Tensor]:
        """Split a flat ``[O, I]`` (``[O, I + 1]`` with bias) vector into the
        layer's parameter shapes."""
        layer = self.layers[name]
        weight = layer.weight
        o = getattr(layer, LayerAdapter.out_attr(layer))
        v = v.view(o, -1)
        out = {}
        if name in self.bias_names:
            out[self.bias_names[name]] = v[:, -1]
            v = v[:, :-1]
        if LayerAdapter.weight_transposed(layer):
            v = v.T
        out[self.weight_names[name]] = v.reshape(weight.shape)
        return out

    def _to_flat(self, name: str, grads: dict[str, Tensor]) -> Tensor:
        """Inverse of :meth:`_to_params`."""
        layer = self.layers[name]
        w = grads[self.weight_names[name]]
        if LayerAdapter.weight_transposed(layer):
            w = w.T
        w = w.reshape(w.shape[0], -1)
        if name in self.bias_names:
            w = torch.cat([w, grads[self.bias_names[name]][:, None]], dim=1)
        return w.flatten()

    def __call__(self, v: dict[str, Tensor], indices: list[int]) -> dict[str, Tensor]:
        """``H_B v`` on the documents ``indices``, a mean over documents like the
        fitted Hessians. Each rank of a process group takes every
        ``world_size``-th document, and the ranks sum their shares."""
        out = {name: torch.zeros_like(v[name]) for name in self.names}
        share = indices[self.rank :: self.world_size]
        # Every rank runs as many micro-batches as the largest share needs, as
        # FSDP's forwards and backwards gather parameters from every rank
        largest = math.ceil(len(indices) / self.world_size)
        for start in range(0, largest, self.micro_batch_size):
            chunk = share[start : start + self.micro_batch_size]
            scale = 1.0 if chunk else 0.0
            chunk = chunk or indices[:1]
            for name, h in self._product(v, chunk, len(indices), scale).items():
                out[name] += h.to(out[name].device)
        if self.world_size > 1:
            for h in out.values():
                dist.all_reduce(h)
        return out

    def _product(
        self, v: dict[str, Tensor], indices: list[int], batch_size: int, scale: float
    ) -> dict[str, Tensor]:
        """This chunk's share of the product over a batch of ``batch_size``,
        times ``scale``."""
        batch = self.data[indices]
        x, y, _, _ = pad_and_tensor(
            batch["input_ids"],
            labels=batch.get("labels"),
            device=self.device,
            sync_max_len=False,
        )
        tangents: dict[str, Tensor] = {}
        for name in self.names:
            tangents.update(self._to_params(name, v[name]))

        # The JVP's forward records no graph, which would also hold the
        # tangents' activations (and FSDP's hooks take no tangents in a forward
        # that records one); a second forward records the graph for the backward.
        with (
            fwAD.dual_level(),
            torch.no_grad(),
            NormTangentDtype(),
            self._forward_params(tangents),
        ):
            jvp = fwAD.unpack_dual(self.model(x).logits[:, :-1]).tangent
            assert jvp is not None
        with self._forward_params() as params:
            logits = self.model(x).logits[:, :-1]

        # Cross-entropy's Hessian in the logits, diag(p) - p p^T, per position.
        mask = (y[:, 1:] != -100).to(logits.device, logits.dtype)
        weight = mask / batch_size * scale
        if self.mean_reduction:
            weight = weight / mask.sum(1, keepdim=True).clamp_min(1)
        with torch.no_grad():
            probs = F.softmax(logits, dim=-1)
            hjvp = probs * (jvp - (probs * jvp).sum(-1, keepdim=True))
            hjvp *= weight[..., None]
        del jvp, probs

        grads = torch.autograd.grad(logits, list(params.values()), hjvp)
        grads = dict(zip(params, grads))
        return {name: self._to_flat(name, grads) for name in self.names}

    @contextmanager
    def _forward_params(self, tangents: dict[str, Tensor] | None = None):
        """The layers' parameters as their forwards run with them, FSDP's
        gathered ones under FSDP, made dual tensors with ``tangents`` if given."""
        params: dict[str, Tensor] = {}
        attrs = {
            n: [("weight", self.weight_names[n])]
            + ([("bias", self.bias_names[n])] if n in self.bias_names else [])
            for n in self.names
        }

        def swap_in(name):
            def hook(layer, args):
                for attr, key in attrs[name]:
                    p = originals[name, attr] = layer._parameters[attr]
                    if tangents is not None:
                        p = fwAD.make_dual(p, tangents[key].to(p.device, p.dtype))
                    layer._parameters[attr] = params[key] = p

            return hook

        def swap_out(name):
            def hook(layer, args, output):
                for attr, _ in attrs[name]:
                    layer._parameters[attr] = originals.pop((name, attr))

            return hook

        originals: dict[tuple[str, str], Tensor] = {}
        handles = []
        for n, layer in self.layers.items():
            handles.append(layer.register_forward_pre_hook(swap_in(n)))
            handles.append(layer.register_forward_hook(swap_out(n)))
        try:
            yield params
        finally:
            for handle in handles:
                handle.remove()


class Astra:
    """Refines a subset of the queries' inverse-Hessian-vector products."""

    def __init__(
        self,
        paths: AstraPaths,
        index_cfg: IndexConfig,
        inversion_cfg: InversionConfig,
        astra_cfg: AstraConfig,
        ev_correction: bool,
        device: str,
    ):
        if inversion_cfg.inversion not in ("damped_inverse", "absolute_damped_inverse"):
            raise ValueError(
                "ASTRA needs inversion='damped_inverse' or 'absolute_damped_inverse'."
            )
        if astra_cfg.gpus_per_process > 1 and index_cfg.fsdp:
            raise ValueError(
                "ASTRA's gpus_per_process > 1 can't be combined with fsdp."
            )

        self.paths = paths
        self.cfg = astra_cfg
        self.logger = get_logger("Astra")
        self.device = device
        self.store_device = "cpu" if astra_cfg.factors_on_cpu else device

        # Ranks that refine every query together each hold and apply the
        # factors of a share of the modules, balanced by the factors' sizes
        self.shared = dist.is_initialized() and dist.get_world_size() > 1
        lambda_dir = (
            "eigenvalue_correction_sharded" if ev_correction else "eigenvalue_sharded"
        )
        shapes = factor_shapes(paths.hessian_path, lambda_dir)
        self.names = list(shapes)
        world_size = dist.get_world_size() if self.shared else 1
        loads = [0] * world_size
        self.owner = {}
        for n in sorted(self.names, key=lambda n: -sum(d * d for d in shapes[n])):
            self.owner[n] = loads.index(min(loads))
            loads[self.owner[n]] += sum(d * d for d in shapes[n])
        rank = dist.get_rank() if self.shared else 0
        self.owned = [n for n in self.names if self.owner[n] == rank]

        if paths.adam_preconditioner_path:
            # _set_adam_damping adds the damping to the eigenvalues
            inversion_cfg = InversionConfig(
                inversion="absolute_damped_inverse", damping_factor=0.0
            )
        # With several GPUs per process each module's factors go to its layer's GPU
        self.preconditioner = FactoredPreconditioner.from_path(
            paths.hessian_path,
            inversion_cfg=inversion_cfg,
            ev_correction=ev_correction,
            device="cpu" if astra_cfg.gpus_per_process > 1 else self.store_device,
            compute_device=self.device if astra_cfg.factors_on_cpu else None,
            modules=self.owned,
        )
        if paths.adam_preconditioner_path:
            self._set_adam_damping(load_file(paths.adam_preconditioner_path))
        elif inversion_cfg.inversion == "absolute_damped_inverse":
            self.damping = {n: inversion_cfg.damping_factor for n in self.names}
        else:
            # A rank holds the eigenvalues of its own modules only; summing
            # over the ranks gives every rank every module's mean
            means = torch.zeros(len(self.names), device=device)
            for i, n in enumerate(self.names):
                if n in self.preconditioner.lambdas:
                    means[i] = self.preconditioner.lambdas[n].to(device).mean()
            if self.shared:
                dist.all_reduce(means)
            self.damping = {
                n: inversion_cfg.damping_factor * mean
                for n, mean in zip(self.names, means)
            }

        model, _ = setup_model_and_peft(
            index_cfg,
            device_map_auto=astra_cfg.gpus_per_process > 1,
            attn_implementation="eager",
        )
        model.eval()
        data, _ = setup_data_pipeline(index_cfg)
        self.hvp = GaussNewtonProduct(
            model,
            data,
            index_cfg,
            self.names,
            astra_cfg.loss_reduction,
            astra_cfg.micro_batch_size,
        )
        if astra_cfg.gpus_per_process > 1 and not astra_cfg.factors_on_cpu:
            self.preconditioner.to_devices(
                {n: self.hvp.layers[n].weight.device for n in self.owned}
            )
        self.num_docs = len(data)
        if (
            paths.adam_preconditioner_path
            and not self.hvp.mean_reduction
            and astra_cfg.adam_loss_scale == 1
        ):
            self.logger.warning(
                "adam_loss_scale is 1 with loss_reduction='sum'; for an optimizer "
                "given the mean loss over tokens, set it to the mean number of "
                "tokens in a document."
            )

    def _set_adam_damping(self, grids: dict[str, Tensor]):
        """Set each weight's damping ``D`` from ``grids``, Adam's
        ``1 / (sqrt(v_hat) + eps)`` for each module's ``[O, I]`` weights, and
        add ``(Q_G ∘ Q_G)^T D (Q_A ∘ Q_A)``, the diagonal of ``D`` in the
        eigenbasis, to the preconditioner's eigenvalues."""
        pre, scale = self.preconditioner, self.cfg.adam_damping_scale()
        self.damping = {}
        for n in self.names:
            d = scale / grids[n].to(self.device, torch.float32)
            self.damping[n] = d.flatten().to(self.store_device)
            if n in pre.lambdas:
                lam = pre.lambdas[n]
                q_g = pre.eigen_g[n].to(self.device)
                q_a = pre.eigen_a[n].to(self.device)
                rotated = q_g.square().T @ d.to(q_g.dtype) @ q_a.square()
                pre.lambdas[n] = lam + rotated.to(lam)

    def _damped(self, n: str, hx: Tensor, x: Tensor) -> Tensor:
        """``(H_B + D) x`` for module ``n``, given ``hx = H_B x``."""
        d = self.damping[n]
        if isinstance(d, Tensor):
            d = d.to(x.device)
        return hx + d * x

    def _read_row(
        self, mmap: np.memmap, offsets, row: int, device: str | None = None
    ) -> dict[str, Tensor]:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The given NumPy array is not writable"
            )
            # Copy: a float32 store read onto the CPU would otherwise alias the
            # read-only file, which CG's in-place updates then write to.
            return {
                n: numpy_to_tensor(mmap[row, slice(*offsets[n])]).to(
                    device or self.device, torch.float32, copy=True
                )
                for n in self.names
            }

    def _objective(
        self, x: dict[str, Tensor], q: dict[str, Tensor], hx: dict[str, Tensor]
    ) -> tuple[float, float]:
        """Return ``(objective, scale_free_objective)`` given ``hx = H_B x``."""
        curv = sum((x[n] @ self._damped(n, hx[n], x[n])).item() for n in self.names)
        qx = sum((x[n] @ q[n].to(x[n].device)).item() for n in self.names)
        scale_free = -(qx * qx) / (2 * curv) if curv > 0 else float("nan")
        return curv / 2 - qx, scale_free

    def _sample_indices(
        self, gen: torch.Generator, pool: list[int] | None
    ) -> list[int]:
        if pool is not None:
            idx = torch.randperm(len(pool), generator=gen)[
                : self.cfg.batch_size
            ].tolist()
            return [pool[i] for i in idx]
        return torch.randperm(self.num_docs, generator=gen)[
            : self.cfg.batch_size
        ].tolist()

    def refine(self, q: dict[str, Tensor], x: dict[str, Tensor], row: int):
        """Minimize ``x^T (H + D) x / 2 - x^T q`` from ``x``. With
        ``keep_best=True``, the SGD solver returns the visited iterate with the
        lowest objective (on the fixed validation batch if ``val_batch_size > 0``);
        otherwise it returns the final iterate."""
        gen = torch.Generator().manual_seed(self.cfg.seed * 1_000_003 + row)
        if self.cfg.solver == "cg":
            indices = torch.randperm(self.num_docs, generator=gen)[
                : self.cfg.batch_size
            ].tolist()
            return self._cg(q, x, row, indices)
        val_indices: list[int] | None = None
        train_pool: list[int] | None = None
        if self.cfg.val_batch_size > 0:
            val_gen = torch.Generator().manual_seed(self.cfg.seed * 1_000_003 + row + 1)
            perm = torch.randperm(self.num_docs, generator=val_gen).tolist()
            n_val = min(self.cfg.val_batch_size, self.num_docs)
            val_indices = perm[:n_val]
            if self.num_docs - n_val >= self.cfg.batch_size:
                train_pool = perm[n_val:]
        q = {n: q[n].to(self.store_device) for n in self.names}
        buf = {n: torch.zeros_like(q[n]) for n in self.names}
        lr, start, objectives, val_objectives = self.cfg.lr, 0, [], []
        best: dict | None = None
        state = self._load_state(row)
        if state is not None:
            start, lr, objectives = state["step"], state["lr"], state["objectives"]
            val_objectives = state.get("val_objectives", [])
            gen.set_state(state["generator"])
            x = {n: state["x"][n].to(x[n]) for n in self.names}
            buf = {n: state["momentum"][n].to(buf[n]) for n in self.names}
            if "best_x" in state:
                best = {k: state[f"best_{k}"] for k in ("step", "objective", "x")}
            self.logger.info(f"query {row}: resuming from step {start}")
        for step in range(start, self.cfg.num_steps):
            if step > 0 and step % self.cfg.lr_decay_interval == 0:
                lr *= self.cfg.lr_decay
            indices = self._sample_indices(gen, train_pool)
            hx = self.hvp(x, indices)
            obj, scale_free = self._objective(x, q, hx)
            objectives.append(obj)
            if val_indices is not None:
                val_obj, val_sf = self._objective(x, q, self.hvp(x, val_indices))
                val_objectives.append(val_obj)
                self.logger.info(
                    f"query {row} step {step}: objective {obj:.6g}, "
                    f"scale-free objective {scale_free:.6g}, "
                    f"val objective {val_obj:.6g}, "
                    f"val scale-free objective {val_sf:.6g}"
                )
                track_objectives = val_objectives
            else:
                self.logger.info(
                    f"query {row} step {step}: objective {obj:.6g}, "
                    f"scale-free objective {scale_free:.6g}"
                )
                track_objectives = objectives
            if self.cfg.keep_best and (
                best is None or track_objectives[-1] < best["objective"]
            ):
                best = {
                    "step": step,
                    "objective": track_objectives[-1],
                    "x": {n: x[n].detach().to("cpu", copy=True) for n in self.names},
                }
            residuals = (
                self._damped(n, hx.pop(n), x[n]) - q[n].to(self.device)
                for n in self.names
            )
            for n, direction in zip(self.names, self._preconditioned(residuals)):
                velocity = buf[n].to(self.device).mul_(self.cfg.momentum)
                velocity.add_(direction.to(self.device))
                x[n].sub_(velocity, alpha=lr)
                buf[n] = velocity.to(self.store_device)
            if self._stalled(track_objectives):
                self.logger.info(
                    f"query {row}: objective stopped falling at step {step}"
                )
                break
            interval = self.cfg.checkpoint_interval
            if interval and (step + 1) % interval == 0:
                self._save_state(
                    row,
                    step + 1,
                    objectives,
                    x=x,
                    momentum=buf,
                    lr=lr,
                    generator=gen.get_state(),
                    **({"val_objectives": val_objectives} if val_indices else {}),
                    **({f"best_{k}": v for k, v in best.items()} if best else {}),
                )
        if self.cfg.keep_best and best is not None:
            final_indices = (
                val_indices
                if val_indices is not None
                else self._sample_indices(gen, train_pool)
            )
            final_obj, _ = self._objective(x, q, self.hvp(x, final_indices))
            if best["objective"] < final_obj:
                self.logger.info(
                    f"query {row}: keeping the iterate of step {best['step']} "
                    f"(objective {best['objective']:.6g} vs final {final_obj:.6g})"
                )
                x = {n: best["x"][n].to(x[n]) for n in self.names}
        return x

    def _stalled(self, objectives: list[float]) -> bool:
        """Whether the mean objective over the last window fell by no more than
        ``early_stop_tol`` of the mean over the window before."""
        w = self.cfg.early_stop_window
        if not w or len(objectives) < 2 * w:
            return False
        before = float(np.mean(objectives[-2 * w : -w]))
        last = float(np.mean(objectives[-w:]))
        return before - last <= self.cfg.early_stop_tol * abs(before)

    def _settings(self) -> dict:
        """Settings a saved state must share to be resumed."""
        keep = ("solver", "loss_reduction", "lr", "momentum", "batch_size")
        keep += ("lr_decay", "lr_decay_interval", "seed")
        keep += ("keep_best", "val_batch_size")
        if self.paths.adam_preconditioner_path:
            keep += ("adam_optimizer_state", "adam_lr_times_steps")
            keep += ("adam_weight_decay", "adam_loss_scale")
        return {k: getattr(self.cfg, k) for k in keep} | {
            "query_path": str(self.paths.query_path),
            "init_path": str(self.paths.init_path),
            # A module's mean damping, when it has one for each weight
            "damping": {
                n: float(d.mean() if isinstance(d, Tensor) else d)
                for n, d in self.damping.items()
            },
        }

    def _state_file(self, row: int) -> Path | None:
        if not self.cfg.checkpoint_interval or not self.paths.checkpoint_path:
            return None
        return Path(self.paths.checkpoint_path) / f"query_{row}.pt"

    def _save_state(self, row: int, step: int, objectives: list[float], **values):
        """Save a query's solver state, with each dict of tensors moved to the CPU."""
        path = self._state_file(row)
        if path is None or self.hvp.rank != 0:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {"step": step, "objectives": objectives, "settings": self._settings()}
        for k, v in values.items():
            state[k] = {n: v[n].cpu() for n in self.names} if isinstance(v, dict) else v
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def _load_state(self, row: int) -> dict | None:
        path = self._state_file(row)
        if path is None or not path.exists():
            return None
        state = torch.load(path)
        if state["settings"] != self._settings():
            self.logger.warning(f"query {row}: {path} has other settings; ignoring it")
            return None
        return state

    def _damped_product(
        self, v: dict[str, Tensor], indices: list[int]
    ) -> dict[str, Tensor]:
        """``(H_B + D) v`` on the documents ``indices``."""
        hv = self.hvp(v, indices)
        return {n: self._damped(n, hv[n], v[n]) for n in self.names}

    def _preconditioned(self, residuals: Iterable[Tensor]) -> Iterator[Tensor]:
        """Each module's residual with its factored inverse applied, in the order
        of ``self.names``, from ``residuals`` in that order. Ranks that refine
        every query together precondition the modules whose factors they hold,
        every rank at the same time, then each module's rank broadcasts its
        result to the other ranks."""
        if not getattr(self, "shared", False):
            for n, r in zip(self.names, residuals):
                yield self.preconditioner.apply({n: r[None]})[n][0]
            return
        rank = dist.get_rank()
        own: dict[str, Tensor] = {}
        like: dict[str, tuple[torch.Size, torch.dtype]] = {}
        for n, r in zip(self.names, residuals):
            like[n] = (r.shape, r.dtype)
            if self.owner[n] == rank:
                out = self.preconditioner.apply({n: r[None]})[n][0]
                own[n] = out.to(self.store_device, r.dtype)
        for n in self.names:
            shape, dtype = like[n]
            if n in own:
                out = own.pop(n).to(self.device)
            else:
                out = torch.empty(shape, dtype=dtype, device=self.device)
            dist.broadcast(out, src=self.owner[n])
            yield out

    def _precondition(self, r: dict[str, Tensor]) -> dict[str, Tensor]:
        """``r`` with each module's factored inverse applied."""
        return dict(zip(self.names, self._preconditioned(r[n] for n in self.names)))

    def _dot(self, u: dict[str, Tensor], v: dict[str, Tensor]) -> float:
        return sum((u[n].double() @ v[n].double()).item() for n in self.names)

    def _cg(
        self, q: dict[str, Tensor], x: dict[str, Tensor], row: int, indices: list[int]
    ):
        """Preconditioned conjugate gradients on the documents ``indices``.

        Holds ``q``, ``x`` and ``r`` on ``store_device`` and preconditions one
        module at a time so ``factors_on_cpu`` bounds GPU solver state to ``p``
        and ``ap`` (matching SGD's two-vector footprint).
        """
        orig_device = next(iter(x.values())).device
        device = getattr(self, "device", orig_device)
        store_device = getattr(self, "store_device", orig_device)
        q = {n: q[n].to(store_device) for n in self.names}

        state = self._load_state(row)
        if state is not None:
            start, objectives, rz = state["step"], state["objectives"], state["rz"]
            x = {n: state["x"][n].to(store_device, x[n].dtype) for n in self.names}
            r = {
                n: state["residual"][n].to(store_device, x[n].dtype) for n in self.names
            }
            p = {n: state["direction"][n].to(device, x[n].dtype) for n in self.names}
            self.logger.info(f"query {row}: resuming from step {start}")
        else:
            x_dev = {n: x[n].to(device) for n in self.names}
            ax = self._damped_product(x_dev, indices)
            del x_dev
            x = {n: x[n].to(store_device) for n in self.names}
            r, p = {}, {}
            rz = 0.0
            for n in self.names:
                r[n] = q[n] - ax.pop(n).to(store_device)
            z = self._preconditioned(r[n] for n in self.names)
            for n, z_n in zip(self.names, z):
                rz += (r[n].to(z_n.device, torch.float64) @ z_n.double()).item()
                p[n] = z_n.to(device, copy=True)
            start, objectives = 0, []
        for step in range(start, self.cfg.num_steps):
            # With r = q - (H_B + D) x, the objective is -(q + r)^T x / 2.
            objectives.append(-(self._dot(q, x) + self._dot(r, x)) / 2)
            self.logger.info(f"query {row} step {step}: objective {objectives[-1]:.6g}")
            ap = self._damped_product(p, indices)
            pap = self._dot(p, ap)
            if pap <= 0:
                self.logger.warning(f"query {row} step {step}: curvature {pap:.3g}")
                break
            alpha = rz / pap
            for n in self.names:
                x[n].add_(p[n].to(store_device), alpha=alpha)
                r[n].sub_(ap.pop(n).to(store_device), alpha=alpha)
            z = {}
            rz_new = 0.0
            preconditioned = self._preconditioned(r[n] for n in self.names)
            for n, z_n in zip(self.names, preconditioned):
                rz_new += (r[n].to(z_n.device, torch.float64) @ z_n.double()).item()
                z[n] = z_n.to(store_device)
            rz, rz_old = rz_new, rz
            if rz == 0:
                self.logger.info(f"query {row}: residual reached 0 at step {step}")
                break
            beta = rz / rz_old
            for n in self.names:
                p[n].mul_(beta).add_(z.pop(n).to(device))
            if self._stalled(objectives):
                self.logger.info(
                    f"query {row}: objective stopped falling at step {step}"
                )
                break
            interval = self.cfg.checkpoint_interval
            if interval and (step + 1) % interval == 0:
                self._save_state(
                    row, step + 1, objectives, x=x, residual=r, direction=p, rz=rz
                )
        return {n: x[n].to(orig_device) for n in self.names}

    def run(self, rows: range):
        query = load_gradients(self.paths.query_path)
        with open(Path(self.paths.query_path) / "info.json") as f:
            query_offsets = column_offsets(json.load(f)["grad_sizes"])
        with open(Path(self.paths.run_path) / "info.json") as f:
            offsets = column_offsets(json.load(f)["grad_sizes"])
        layout = load_gradients(self.paths.run_path)
        out = np.memmap(
            Path(self.paths.run_path) / "gradients.bin",
            dtype=layout.dtype,
            mode="r+",
            shape=layout.shape,
        )
        init_path = self.paths.init_path
        init = load_gradients(init_path) if init_path else None
        for row in rows:
            # Read query (and CG's iterate) onto store_device so factors_on_cpu
            # keeps them off the GPU
            q = self._read_row(query, query_offsets, row, self.store_device)
            x_device = self.store_device if self.cfg.solver == "cg" else self.device
            if init is None:
                x = {n: x_n.to(x_device) for n, x_n in self._precondition(q).items()}
            else:
                x = self._read_row(init, offsets, row, x_device)
            x = self.refine(q, x, row)
            # Under FSDP every rank refines every row to the same solution
            if self.hvp.rank == 0:
                for n in self.names:
                    out[row, slice(*offsets[n])] = x[n].cpu().numpy()
                out.flush()


def astra_worker(
    rank: int,
    local_rank: int,
    world_size: int,
    paths: AstraPaths,
    index_cfg: IndexConfig,
    inversion_cfg: InversionConfig,
    astra_cfg: AstraConfig,
    ev_correction: bool,
):
    """Refine this rank's share of the queries; each rank holds the full
    factors. Under FSDP or ``share_documents`` the ranks refine every query
    together, each taking a share of every batch's documents and holding the
    factors of a share of the modules."""
    # A rank with several GPUs sees only its own, numbered from 0
    gpu = 0 if astra_cfg.gpus_per_process > 1 else local_rank
    device = get_device(gpu)
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    num_queries = load_gradients(paths.query_path).shape[0]
    if index_cfg.fsdp or astra_cfg.share_documents:
        init_dist(rank, gpu, world_size)
        rows = range(num_queries)
    else:
        per_rank = math.ceil(num_queries / world_size)
        rows = range(rank * per_rank, min((rank + 1) * per_rank, num_queries))
    Astra(paths, index_cfg, inversion_cfg, astra_cfg, ev_correction, device).run(rows)
