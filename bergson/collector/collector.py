import dataclasses
import functools
import inspect
import math
import os
from abc import ABC, abstractmethod
from contextlib import ContextDecorator, nullcontext
from dataclasses import astuple, dataclass, field
from fnmatch import fnmatchcase
from typing import (
    Any,
    Callable,
    Iterator,
    Literal,
    Mapping,
    Optional,
    cast,
)

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from jaxtyping import Float
from peft import PeftModel
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import Tensor
from torch.profiler import (
    ProfilerActivity,
    profile,
    record_function,
    schedule,
    tensorboard_trace_handler,
)
from torch.utils.hooks import RemovableHandle
from tqdm.auto import tqdm
from transformers import PreTrainedModel

from bergson.collector.grad_checkpointing import grad_checkpointing
from bergson.collector.hadamard import hadamard_project
from bergson.collector.nemotron import nemotron_causal_mask
from bergson.collector.projection_matrix import random_matrix
from bergson.config import AttentionConfig, HessianConfig, IndexConfig
from bergson.data import compute_num_token_grads, get_span_rows, pad_and_tensor
from bergson.gradients import (
    AdafactorNormalizer,
    AdamNormalizer,
    GradientProcessor,
    LayerAdapter,
    OuterProductGradients,
)
from bergson.hessians.preconditioner import FactoredPreconditioner
from bergson.moe import expert_layers, is_routed
from bergson.moe.batched_experts import EXPERT_SUMS_ATTR, ExpertLayer
from bergson.spans import position_spans, routed_span_gather, span_gather
from bergson.utils.logger import get_logger
from bergson.utils.peft import set_peft_enabled
from bergson.utils.utils import assert_type, start_gradient


@dataclass
class HookCollectorBase(ContextDecorator, ABC):
    """
    Abstract base class for collectors that attach forward and backward hooks to model
    layers.

    Automatically discovers supported modules in the model, registers hooks during
    context entry, and provides lifecycle methods (setup/teardown) for subclasses to
    implement custom logic.

    Assumes module activation shape is [N, S, I] and activation gradient shape [N,S,O]
    where N=batch size, S=sequence length, I=input dimension, O=output dimension.

    Subclasses must implement:
        - setup(): Initialize state (buffers, dicts, etc.)
        - teardown(): Clean up and save results
        - forward_hook(): Process activations during forward pass
        - backward_hook(): Process gradients during backward pass
    """

    model: nn.Module
    """ The model to attach forward and backward hooks to. """

    filter_modules: str | None = None
    """If provided, a glob pattern to filter out modules from gradient collection.
    For example, "transformer.h.*.mlp.*" will exclude all MLP layers in a
    standard transformer architecture."""

    target_modules: set[str] | None = None
    """
    Set of module names to attach hooks to. Should consist only of supported modules
    (see LayerAdapter.supported_modules). If None, hooks are attached to all supported
    layers in the model.
    """

    processor: GradientProcessor = field(default_factory=GradientProcessor)
    """Configuration for processing and compressing gradients."""

    attention_cfgs: dict[str, AttentionConfig] = field(default_factory=dict)
    """
    Optional configuration specifying how to split up the attention module gradients
    into per-head gradients. See also bergson.config.AttentionConfig.
    """

    attribute_tokens: bool = False
    """When True, compute per-position gradients instead of per-example."""

    span_column: str | None = None
    """Compute gradients for continugous spans within each document when span
    starting indices are defined in this dataset column."""

    lo: float = float("-inf")
    """Lower clamp bound for gradients. May be narrowed in subclass ``setup()``."""

    hi: float = float("inf")
    """Upper clamp bound for gradients. May be narrowed in subclass ``setup()``."""

    mod_grads: dict = field(default_factory=dict)
    """Gradients collected for the current batch, keyed by module name."""

    save_dtype: torch.dtype = torch.float32
    """Dtype gradients are cast to on the way out. Set in subclass ``setup()``."""

    projection_preconditioner: FactoredPreconditioner | None = None
    """Applied to each module's gradient before a global projection, leaving the
    result in the Hessian's eigenbasis."""

    logger = get_logger("HookCollectorBase", level="INFO")

    def __post_init__(
        self,
    ):
        """Init, discover target modules, and call setup()."""
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        # Collectors project new gradients with the processor's settings, which
        # a loaded index's processor can't reproduce if its version is older.
        self.processor.check_projection_version()

        self._fwd_hooks: list[RemovableHandle] = []
        self._bwd_hooks: list[RemovableHandle] = []
        self._current_collection_mask: Tensor | None = None
        # The batch's tensors copied to each GPU of a split model.
        self._batch_copies: dict[tuple[str, torch.device], Tensor] = {}
        self._moved_normalizers: dict[str, Any] = {}
        self._current_spans: tuple[Tensor, Tensor] | None = None
        self._current_position_spans: Tensor | None = None
        self._started: dict[int, tuple[Tensor, Tensor]] = {}
        self.hooks_paused = False

        # Discover target modules using the static method
        self.target_info = self.discover_targets(
            self.model,
            self.target_modules,
            self.processor.include_bias,
            self.filter_modules,
        )

        # Validate that attention_cfgs keys match actual module names
        if unknown := set(self.attention_cfgs) - set(self.target_info):
            raise ValueError(
                f"attention_cfgs contains module names not found in the model: "
                f"{unknown}. Available modules: {set(self.target_info)}"
            )

        # Allow subclasses to perform custom initialization
        self.setup()

    @staticmethod
    def discover_targets(
        model: nn.Module,
        target_modules: set[str] | None = None,
        include_bias: bool = False,
        filter_modules: str | None = None,
    ) -> dict[str, tuple[torch.device, torch.Size, bool]]:
        """
        Discover target modules without instantiating a collector.

        This is useful when you need target_info early (e.g., to allocate buffers)
        before creating the actual collector instance.

        Args:
            model: The model to scan for supported layers, see
            LayerAdapter.supported_modules.
            target_modules: Optional set of module names to filter. If None, all
            supported layers are included.
            include_bias: Whether to track bias parameters for modules that have them.
            filter_modules: Optional glob pattern to exclude modules by name
            (e.g., "*.lm_head").

        Returns:
            Dictionary mapping module names to
                (device, weight_shape, collect_bias) tuples.
        """
        target_info = {}
        for name, layer in model.named_modules():
            if not isinstance(layer, LayerAdapter.supported_modules):
                continue

            if target_modules is not None and name not in target_modules:
                continue

            if filter_modules and any(
                fnmatchcase(name, pat.strip()) for pat in filter_modules.split(",")
            ):
                continue

            collect_bias = getattr(layer, "bias", None) is not None and include_bias

            o = getattr(layer, LayerAdapter.out_attr(layer))
            i = getattr(layer, LayerAdapter.in_attr(layer))
            weight_shape = torch.Size([o, i])

            target_info[name] = (
                layer.weight.device,
                weight_shape,
                collect_bias,
            )
        return target_info

    @staticmethod
    def get_head_name(name: str, head_idx: int) -> str:
        """Get the name of an attention head with index `head_idx` in a
        module with name `name`."""
        return f"{name}.head_{head_idx}"

    @staticmethod
    def split_attention_heads(fn):
        """Decorator that splits attention module calls into per-head calls."""

        @functools.wraps(fn)
        def wrapper(self, module, g):
            name = module._name

            if name not in self.attention_cfgs:
                return fn(self, module, g)

            num_heads, head_size, head_dim = astuple(self.attention_cfgs[name])

            # Save state
            orig_name = module._name
            orig_out = getattr(module, LayerAdapter.out_attr(module))

            assert num_heads * head_size == orig_out, (
                f"{name}: num_heads * head_size = {num_heads * head_size} does "
                f"not cover the module's {orig_out} output features"
            )

            setattr(module, LayerAdapter.out_attr(module), head_size)

            for h in range(num_heads):
                module._name = self.get_head_name(name, h)
                try:
                    head_g = torch.narrow(g, head_dim, h * head_size, head_size)
                except Exception as e:
                    print(
                        f"Error processing gradient of shape {g.shape} for head {h}"
                        f" in module {name}. Provided head config may be incorrect. "
                        f"Head config: head dim {head_dim}, head size {head_size},"
                        f" num heads {num_heads}."
                    )
                    raise e
                fn(self, module, head_g)

            # Restore
            module._name = orig_name
            setattr(module, LayerAdapter.out_attr(module), orig_out)

        return wrapper

    @staticmethod
    def split_head_name(name: str) -> tuple[str, int] | None:
        """Split ``"<module>.head_<i>"`` into ``("<module>", i)``, else None."""
        base, sep, suffix = name.rpartition(".head_")
        if not sep or not suffix.isdigit():
            return None
        return base, int(suffix)

    def _stored_normalizer(self, key: str, name: str):
        """The processor's normalizer under ``key``, moved to module ``name``'s
        device the first time: it's loaded onto a split model's first GPU."""
        normalizer = self._moved_normalizers.get(key) or self.processor.normalizers.get(
            key
        )
        if normalizer is None or name not in self.target_info:
            return normalizer
        device = self.target_info[name][0]
        fields = {
            field.name: getattr(normalizer, field.name)
            for field in dataclasses.fields(cast(Any, normalizer))
        }
        if all(
            not isinstance(value, Tensor) or value.device == device
            for value in fields.values()
        ):
            return normalizer
        normalizer = type(normalizer)(
            **{
                field: value.to(device) if isinstance(value, Tensor) else value
                for field, value in fields.items()
            }
        )
        self._moved_normalizers[key] = normalizer
        return normalizer

    def normalizer_for(self, name: str):
        """The normalizer for module `name`.

        Normalizers are keyed by the unsplit module name, so a split attention
        head looks up its parent and takes the slice of the output dimension it
        covers.
        """
        normalizer = self._stored_normalizer(name, name)
        if normalizer is not None:
            return normalizer

        split = self.split_head_name(name)
        if split is None:
            return None

        base, head_idx = split
        normalizer = self._stored_normalizer(base, name)
        if normalizer is None or base not in self.attention_cfgs:
            return normalizer

        head_size = self.attention_cfgs[base].head_size
        lo, hi = head_idx * head_size, (head_idx + 1) * head_size

        if isinstance(normalizer, AdamNormalizer):
            bias = normalizer.bias_avg_sq
            return AdamNormalizer(
                normalizer.weight_avg_sq[lo:hi],
                bias[lo:hi] if bias is not None else None,
            )
        if isinstance(normalizer, AdafactorNormalizer):
            bias = normalizer.bias_avg_sq
            return AdafactorNormalizer(
                normalizer.row[lo:hi],
                normalizer.col,
                bias[lo:hi] if bias is not None else None,
            )
        return normalizer

    @property
    def attribute_spans(self) -> bool:
        return self.span_column is not None

    @property
    def per_module_projection_dim(self) -> int | None:
        """Per-module projection dimension, or None if projection is disabled."""
        if self.processor.projection_target == "global":
            return None
        return self.processor.projection_dim or None

    def shapes(self) -> Mapping[str, torch.Size]:
        """Return the shapes of the gradients collected by this collector."""
        if self.processor.projection_target == "global":
            assert self.processor.projection_dim is not None
            return {"gradients": torch.Size((self.processor.projection_dim,))}

        proj_shape = (
            torch.Size((p_dim, p_dim))
            if (p_dim := self.per_module_projection_dim) is not None
            else None
        )

        shapes = {}
        for name, (_, target_shape, collect_bias) in self.target_info.items():
            if name in self.attention_cfgs:
                attention_cfg = self.attention_cfgs[name]
                if proj_shape:
                    head_shape = proj_shape
                else:
                    # Mutate the attention module's shape to get the attention
                    # head shape
                    attention_shape = list(target_shape)
                    # - 2 because we're excluding the batch and sequence activation
                    # dimensions
                    attention_shape[attention_cfg.head_dim - 2] = (
                        attention_cfg.head_size
                    )
                    if collect_bias:
                        attention_shape[-1] += 1
                    head_shape = torch.Size(attention_shape)

                shapes.update(
                    {
                        self.get_head_name(name, h): head_shape
                        for h in range(attention_cfg.num_heads)
                    }
                )
            else:
                if proj_shape:
                    shapes[name] = proj_shape
                else:
                    grad_shape = list(target_shape)
                    if collect_bias:
                        grad_shape[-1] += 1
                    shapes[name] = torch.Size(grad_shape)

        return shapes

    @staticmethod
    def projection_identifier(
        name: str, role: Literal["left", "right", "single"], seed: int | None
    ) -> str:
        """Name (and seed) of parameter ``name``'s ``role`` projection matrix"""
        identifier = f"{name}/{role}"
        if seed is not None:
            identifier = f"{identifier}/seed{seed}"
        return identifier

    def projection(
        self,
        name: str,
        m: int,
        n: int,
        role: Literal["left", "right", "single"],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return the `role` projection matrix for parameter `name` of shape [m, n]."""
        key = (name, role, device)
        if key in self.processor._projection_matrices:
            return self.processor._projection_matrices[key]

        # Hadamard projections are global, so they never form module matrices.
        assert self.processor.projection_type != "hadamard"
        A = create_module_projection_matrix(
            name,
            role,
            m,
            n,
            dtype,
            device,
            self.processor.projection_type,
            self.processor.projection_scale,
            self.processor.projection_seed,
        )
        self.processor._projection_matrices[key] = A
        return A

    def accumulate_global_projection(
        self, name: str, P: Tensor | OuterProductGradients
    ) -> bool:
        """Project ``P`` with module ``name``'s block of the global projection
        matrix and accumulate it into the single ``"gradients"`` key of
        ``self.mod_grads``.

        Returns ``False`` and does nothing when
        ``projection_target != "global"``, for use as a ``backward_hook``
        early-out.
        """
        if self.processor.projection_target != "global":
            return False

        preconditioner = self.projection_preconditioner
        if preconditioner is not None and name in preconditioner.eigen_a:
            grads = P.flatten(1) if isinstance(P, Tensor) else P
            P = preconditioner.apply({name: grads}, rotate_back=False)[name]
        self.add_global_projection(name, P)
        return True

    def add_global_projection(
        self, name: str, P: Tensor | OuterProductGradients
    ) -> None:
        """Project module ``name``'s gradients, preconditioned if they need to be, and
        add them to the ``"gradients"`` key of ``self.mod_grads``."""
        assert self.processor.projection_dim is not None
        projected = project_global(
            self.projection_identifier(name, "single", self.processor.projection_seed),
            P,
            self.processor.projection_dim,
            self.processor.projection_type,
            self.processor.projection_scale,
        )  # [N, proj_dim]
        if "gradients" in self.mod_grads:
            # The model may be split across GPUs.
            self.mod_grads["gradients"].add_(
                projected.to(self.mod_grads["gradients"].device)
            )
        else:
            self.mod_grads["gradients"] = projected

    def finalize_global_projection(self) -> None:
        """Move the accumulated global gradient to CPU / the save dtype.

        Called from ``process_batch``; accumulation stays on the compute
        device across the backward pass.
        """
        if self.processor.projection_target != "global":
            return
        self.mod_grads["gradients"] = self.mod_grads["gradients"].to(
            device="cpu", dtype=self.save_dtype, non_blocking=True
        )

    def num_rows(self, data: Dataset) -> int:
        """Number of gradient rows accumulated into an autocorrelation Gram
        over ``data``: one per gradient-carrying token when
        ``attribute_tokens`` is set, one per span when ``attribute_spans`` is,
        else one per document. Used to normalize the Gram into a second moment
        over the matching unit."""
        if self.attribute_tokens:
            return int(compute_num_token_grads(data).sum())
        if self.attribute_spans:
            column = assert_type(str, self.span_column)
            return int(get_span_rows(data, column)[0].sum())
        return len(data)

    def with_batch(
        self,
        collection_mask: Tensor | None = None,
        spans: tuple[Tensor, Tensor] | None = None,
    ) -> "HookCollectorBase":
        """
        Set the current collection mask before entering the context.

        This allows hooks to access the mask during forward/backward passes.
        Usage:
            with collector.with_batch(collection_mask):
                # forward/backward pass
                # hooks can access self._current_collection_mask

        Args:
            collection_mask: Optional boolean tensor of shape [batch_size, seq_len],
                aligned with input positions, marking which positions the hooks
                collect. This normally spans every real (non-padding) position
                but each sequence's last.
            spans: Optional ``(index, valid)`` pair from :func:`span_gather`,
                grouping the batch's positions into the rows ``attribute_spans``
                sums over.

        Returns:
            self, for use as a context manager.
        """
        self._current_collection_mask = collection_mask
        self._current_spans = spans
        self._current_position_spans = None
        self._batch_copies.clear()
        self._started.clear()
        return self

    def on_device(
        self, key: str, value: Tensor | None, device: torch.device
    ) -> Tensor | None:
        """``value``, one of the batch's tensors, on ``device``, copied once per
        batch for each GPU of a split model."""
        if value is None or value.device == device:
            return value
        if (key, device) not in self._batch_copies:
            self._batch_copies[key, device] = value.to(device)
        return self._batch_copies[key, device]

    def collection_mask(self, module: nn.Module) -> Tensor | None:
        """The mask over ``module``'s gradient-carrying positions, on its device.
        Supports the ``_positions`` grid, each row's source sequence position,
        which an expanded MoE expert must populate in the forward pass."""
        device = assert_type(Tensor, module.weight).device
        mask = self.on_device("mask", self._current_collection_mask, device)
        positions = getattr(module, "_positions", None)
        if positions is None:
            return mask

        real = positions >= 0
        if mask is None:
            return real
        return real & mask.gather(1, positions.clamp(min=0))

    def spans(self, module: nn.Module) -> tuple[Tensor, Tensor]:
        """The ``(index, valid)`` pair gathering ``module``'s rows into the
        batch's spans. Supports the ``_positions`` grid of an expanded MoE
        expert, whose rows are gathered by their source sequence positions."""
        assert self._current_spans is not None, "Span grouping missing for batch"
        device = assert_type(Tensor, module.weight).device
        positions = getattr(module, "_positions", None)
        if positions is None:
            index, valid = self._current_spans
            return (
                assert_type(Tensor, self.on_device("span_index", index, device)),
                assert_type(Tensor, self.on_device("span_valid", valid, device)),
            )

        holding = self.on_device(
            "position_spans", self.current_position_spans(), device
        )
        return routed_span_gather(
            assert_type(Tensor, holding), positions, len(self._current_spans[0])
        )

    def current_position_spans(self) -> Tensor | None:
        """The span holding each position [N, S] of the batch, -1 for a position in
        no span, or None unless ``attribute_spans``."""
        if self.attribute_spans and self._current_position_spans is None:
            assert self._current_spans is not None, "Span grouping missing for batch"
            mask = self._current_collection_mask
            assert mask is not None, "Collection mask missing for batch"
            self._current_position_spans = position_spans(
                *self._current_spans, mask.shape
            )
        return self._current_position_spans

    def __enter__(self):
        """Register forward and backward hooks on all target modules."""
        if self.attribute_tokens and any(
            is_routed(self.model.get_submodule(name)) for name in self.target_info
        ):
            raise ValueError("Per-token attribution is incompatible with MoE experts.")

        batched = self.batch_experts()
        for name in self.target_info:
            if name in batched:
                continue
            layer = self.model.get_submodule(name)

            # Store module name for use in hook callbacks
            layer._name = name  # type: ignore[attr-defined]
            layer._collect_bias = self.target_info[name][2]  # type: ignore[attr-defined]

            # Register hooks
            start_hook = layer.register_forward_pre_hook(self._start_gradient)
            self._fwd_hooks.append(start_hook)

            fwd_hook = layer.register_forward_hook(self._process_input)
            self._fwd_hooks.append(fwd_hook)

            bwd_hook = layer.register_full_backward_hook(self._process_grad)
            self._bwd_hooks.append(bwd_hook)

        return self

    @functools.cached_property
    def expert_layers(self) -> list[ExpertLayer]:
        """The MoE layers whose experts can run in batches."""
        return expert_layers(self.model)

    def batch_experts(self) -> set[str]:
        """Have MoE experts run in batches that sum their rows without hooks, for
        collectors that support it. Returns the names of the modules covered."""
        return set()

    def _start_gradient(self, module: nn.Module, inp: tuple):
        """Internal forward pre-hook that has the backward pass reach ``module``
        when nothing before it requires grad, so it runs no further back."""
        x = inp[0]
        if x.requires_grad or not torch.is_grad_enabled():
            return None

        # Modules that take the same input keep taking the same tensor
        held = self._started.get(id(x))
        if held is None or held[0] is not x:
            held = self._started[id(x)] = (x, start_gradient(x))
        return (held[1], *inp[1:])

    def _process_input(self, module: nn.Module, inp: tuple, _):
        """Internal forward hook that extracts input and delegates to subclass."""
        if self.hooks_paused:
            return

        x = inp[0].detach()
        assert x.ndim == 3, f"Expected input of shape [N, S, I], got {x.shape}"

        self.forward_hook(module, x)

    def _process_grad(self, module: nn.Module, _, grad_out):
        """Internal backward hook that extracts gradient and delegates to subclass."""
        # Sanity checks
        assert isinstance(module, LayerAdapter.supported_modules), (
            f"Expected a module of type {LayerAdapter.supported_modules}, "
            f"got {type(module)}"
        )

        g = grad_out[0].detach()  # [N, S, O]

        self.backward_hook(module, g)
        if hasattr(module, "_inputs"):
            del module._inputs

    def __exit__(self, exc_type, exc, tb):
        """Clean up hooks and allow subclass cleanup."""
        # Clean up temporary attributes
        for layer in self.model.modules():
            for attr in ("_inputs", "_name", "_positions", EXPERT_SUMS_ATTR):
                if hasattr(layer, attr):
                    delattr(layer, attr)

        # Remove all registered hooks
        for h in self._fwd_hooks:
            h.remove()
        for h in self._bwd_hooks:
            h.remove()
        self._fwd_hooks.clear()
        self._bwd_hooks.clear()
        self._started.clear()

        return False

    @abstractmethod
    def setup(self) -> None:
        """
        Called at the end of __post_init__.

        Override to perform custom initialization such as:
        - Allocating buffers or dictionaries
        - Loading pretrained weights or data
        - Initializing accumulators
        """
        pass

    @abstractmethod
    def teardown(self) -> None:
        """
        Called at the end.

        Override to perform custom cleanup such as:
        - Saving results to disk
        - Flushing buffers
        - Computing final statistics
        - Freeing resources
        """
        pass

    def state_dict(self) -> dict:
        """The running state a checkpointed run saves between batches."""
        raise NotImplementedError(f"{type(self).__name__} cannot be checkpointed")

    def load_state_dict(self, state: dict) -> None:
        """Restore state saved by :meth:`state_dict`."""
        raise NotImplementedError(f"{type(self).__name__} cannot be checkpointed")

    def forward_hook(self, module: nn.Module, a: Float[Tensor, "N S I"]) -> None:
        """
        Cache activations for gradient computation with normalizer preprocessing
        and compress via random projection if configured.
        Stores result in module._inputs for use in backward_hook.
        """
        p = self.per_module_projection_dim
        name = assert_type(str, module._name)
        i = getattr(module, LayerAdapter.in_attr(module))
        normalizer = self.normalizer_for(name)

        if isinstance(normalizer, AdamNormalizer):
            module._inputs = a
            return
        if isinstance(normalizer, AdafactorNormalizer):
            a_factor = normalizer.col.add(1e-30)
            a_factor = a_factor.rsqrt()
            a = a * a_factor.type_as(a)  # [N, S, I] * [I] → [N, S, I]

        # With a bias, the backward hook projects a together with the bias column
        if p is not None and not module._collect_bias:
            a_projection = self.projection(name, p, i, "right", a.device, a.dtype).T
            a = a @ a_projection  # [N, S, I(+1)] @ [I(+1), p] → [N, S, p]

        module._inputs = a

    def double_sided_projection(self, name: str, P: Tensor, p: int, o: int, i: int):
        g_projection = self.projection(name, p, o, "left", P.device, P.dtype)
        a_projection = self.projection(name, p, i, "right", P.device, P.dtype).T
        return g_projection @ P @ a_projection

    def _module_gradient(
        self, module: nn.Module, g: Float[Tensor, "N S O"]
    ) -> OuterProductGradients | Tensor:
        """Return the per-sample (or per-token) module gradients as the vectors
        they are formed from.

        Handles normalizer preprocessing, bias gradients, per-module random
        projection, ``attribute_tokens`` and ``attribute_spans``, but not global
        random projection.
        Adam normalizes each entry, so with projection its gradients are formed
        before they are projected, and returned as a [rows, p, p] tensor.
        """
        a = module._inputs  # [N, S, I/q]
        assert isinstance(a, torch.Tensor), "Activation cache missing for module"
        name = assert_type(str, module._name)
        p = self.per_module_projection_dim
        i = getattr(module, LayerAdapter.in_attr(module))
        o = getattr(module, LayerAdapter.out_attr(module))
        normalizer = self.normalizer_for(name)

        if self.attribute_tokens:
            # Drop uncollected positions (padding and each sequence's last
            # position) before forming any [O, I] gradients
            mask = self.collection_mask(module)
            g, a = g[mask], a[mask]  # [T, O], [T, I/q]

        if self.attribute_spans:
            # Group the positions into spans, then let the per-example path sum
            # each span's outer products. Zeroing g at the padded positions
            # drops them from both that sum and the bias gradient's.
            index, valid = self.spans(module)
            g = g.flatten(0, 1)[index].masked_fill_(~valid.unsqueeze(-1), 0.0)
            a = a.flatten(0, 1)[index]  # [K, L, O], [K, L, I/q]

        adam = isinstance(normalizer, AdamNormalizer)

        # Gate on the per-module flag, as shapes(), discover_targets() and
        # the forward hook do: in a mixed-bias model (e.g. Qwen2) the
        # biasless modules have no bias_avg_sq. The bias gradient takes g's
        # dtype, which fp32 normalizers would otherwise promote.
        bias = None
        if module._collect_bias:
            bias = g if normalizer is None else normalizer.normalize_bias(g)
            if not self.attribute_tokens:
                bias = bias.sum(dim=1)  # [N, O]
            bias = bias.type_as(g)

        if isinstance(normalizer, AdafactorNormalizer):
            # Apply row normalization to g (for weights)
            g_factor = normalizer.row.add(1e-30)
            g_factor = g_factor.mean().sqrt() * g_factor.rsqrt()
            g = g * g_factor.type_as(g)  # [..., O] * [O] → [..., O]

        divisor = normalizer.weight_denominator() if adam else None
        bias_col = None
        if p is not None and not adam:
            # The forward hook already projected a, unless it has to be
            # projected together with the bias column
            g_projection = self.projection(name, p, o, "left", g.device, g.dtype)
            g = g @ g_projection.T
            if bias is not None:
                a_projection = self.projection(
                    name, p, i + 1, "right", g.device, g.dtype
                )
                a = a @ a_projection[:, :i].T
                bias = bias @ g_projection.T
                bias_col = a_projection[:, i]
        elif bias is not None:
            a = F.pad(a, (0, 1))
            bias_col = a.new_zeros(i + 1)
            bias_col[i] = 1
            if divisor is not None:
                divisor = F.pad(divisor, (0, 1), value=1.0)

        grads = OuterProductGradients(g, a, bias, bias_col, divisor)
        if p is not None and adam:
            P = grads.materialize()
            return self.double_sided_projection(name, P, p, o, a.shape[-1])
        return grads

    def _materialize_gradient(self, grads: OuterProductGradients | Tensor) -> Tensor:
        """Flatten and clamp the gradients, forming them if needed."""
        if isinstance(grads, OuterProductGradients):
            grads = grads.materialize()
        return grads.flatten(1).clamp_(self.lo, self.hi)

    def _compute_gradient(self, module: nn.Module, g: Float[Tensor, "N S O"]) -> Tensor:
        """Compute the flattened, clamped per-sample (or per-token) module
        gradients. Does not handle global random projection."""
        return self._materialize_gradient(self._module_gradient(module, g))

    @abstractmethod
    def backward_hook(self, module: nn.Module, g: Float[Tensor, "N S O"]) -> None:
        """
        Process gradients during the backward pass.

        Args:
            module: The module whose backward pass triggered this hook. The module name
                is available via module._name.
            g: Gradient with respect to module output, shape [N, S, O] where N=batch
                size, S=sequence length, O=output dimension.
        """
        pass

    @abstractmethod
    def process_batch(self, indices: list[int], **kwargs) -> None:
        """
        Process collected data for a batch. This is called after each
        forward/backward pass. See also CollectorComputer.run_with_collector_hooks.

        Args:
            indices: List of data indices in the current batch
            **kwargs: Additional batch-specific data (e.g., losses)
        """
        pass


def rng_state(device: torch.device) -> dict[str, Tensor]:
    """The RNG states sampled labels draw from, so a resumed run samples the
    same ones."""
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def set_rng_state(state: dict[str, Tensor], device: torch.device) -> None:
    """Restore RNG states saved by :func:`rng_state`."""
    torch.set_rng_state(state["cpu"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


class CollectorComputer:
    """
    Orchestrates gradient collection by running forward/backward passes over a dataset.

    Iterates through batches of data, computes losses, triggers backpropagation, and
    delegates gradient processing to the provided collector. Supports distributed
    training and optional profiling via PyTorch profiler via cfg.profile flag.
    """

    def __init__(
        self,
        model: PreTrainedModel | PeftModel,
        data: Dataset,
        *,
        collector: HookCollectorBase,
        batches: list[list[int]] | None = None,
        cfg: IndexConfig,
        checkpoint_path: str | None = None,
        checkpoint_interval: int = 0,
        checkpoint_settings: dict | None = None,
    ):
        """
        Initialize the CollectorComputer.

        Args:
            model: The model to collect gradients from.
            data: HuggingFace Dataset containing input_ids and optionally labels.
            collector: A HookCollectorBase instance that will process the gradients
            via hooks.
            batches: List of index lists defining how to batch the data. If None,
                defaults to batch size 1 (each sample processed individually).
            cfg: IndexConfig controlling all other hyperparameters.
            checkpoint_path: Directory each rank saves the collector's state to,
                and resumes from when a saved state is there.
            checkpoint_interval: Documents, over all ranks, between saves. 0
                disables saving.
            checkpoint_settings: Settings the saved state depends on; resuming
                with different ones is an error.
        """
        # Model
        self.model = model
        self.device = torch.device(model.device)  # type: ignore[attr-defined]

        # Data
        self.data = data
        # Batch size one by default
        if batches is None:
            batches = [[idx] for idx in range(len(data))]
        self.batches = batches

        self.forward_backward = fwd_bwd_factory(cfg)

        # Collector
        self.collector = collector

        # Checkpointing
        self.checkpoint_path = checkpoint_path
        self.checkpoint_interval = checkpoint_interval
        # This rank's batches change with the dataset, token budget and world size.
        self.checkpoint_settings = {**(checkpoint_settings or {}), "batches": batches}

        # Other
        self.cfg = cfg
        self.logger = get_logger(
            "CollectorComputer", level="DEBUG" if cfg.debug else "INFO"
        )

        # Distributed related
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

        self.logger.info(
            "Tracking %d modules: %s",
            len(collector.target_info),
            list(collector.target_info.keys()),
        )

    def _setup_profiler(self):
        """Set up profiler if profiling is enabled."""
        if not self.cfg.profile:
            return nullcontext()

        trace_handler = tensorboard_trace_handler(
            dir_name="profiler_logs", worker_name=f"rank_{self.rank}", use_gzip=True
        )
        my_schedule = schedule(wait=0, warmup=0, active=4, repeat=1)
        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            on_trace_ready=trace_handler,
            schedule=my_schedule,
            record_shapes=True,
            with_stack=True,
            profile_memory=True,
            with_modules=True,
        )

        log_dir = "profiler_logs"
        os.makedirs(log_dir, exist_ok=True)

        return prof

    def run_with_collector_hooks(
        self,
        desc: Optional[str] = None,
    ):
        """
        Run the main computation loop over all batches.

        For each batch: computes forward pass, calculates loss, triggers backward pass
        (which invokes collector hooks), then calls collector.process_batch(). After
        all batches are processed, calls collector.teardown().

        Args:
            desc: Optional description string for the tqdm progress bar.
        """
        if self.checkpoint_interval:
            # Fail before the first batch, not at the first save.
            self.collector.state_dict()
        start, processed = (
            self._load_checkpoint() if self.checkpoint_interval else (0, 0)
        )
        total_processed = torch.tensor(processed, device=self.device)
        docs_since_save = 0
        prof = self._setup_profiler()
        checkpointing = grad_checkpointing(
            self.model, self.collector, self.cfg.grad_checkpointing
        )
        step = 0
        with prof, checkpointing, nemotron_causal_mask(self.collector.model):
            for batches_done, indices in enumerate(
                tqdm(
                    self.batches[start:],
                    desc=f"Computing {desc}",
                    initial=start,
                    total=len(self.batches),
                ),
                start=start + 1,
            ):
                batch = self.data[indices]

                # Local padding only: bin-packer enforces a per-rank
                # ``max_len × batch_size ≤ N`` budget that a global-max
                # all-reduce would silently violate.
                x, y, _, collection_mask = pad_and_tensor(
                    batch["input_ids"],
                    labels=batch.get("labels"),
                    device=self.device,
                    sync_max_len=False,
                )
                # Must count the same positions the collectors ingest.
                total_processed += collection_mask.sum()

                spans = None
                if self.collector.attribute_spans:
                    spans = span_gather(
                        batch,
                        assert_type(str, self.collector.span_column),
                        x.shape[1],
                        self.device,
                    )

                with (
                    self.collector.with_batch(collection_mask, spans),
                    (
                        record_function(f"step_{step}")
                        if self.cfg.profile
                        else nullcontext()
                    ),
                ):
                    losses = self.forward_backward(self.model, x, y, batch)

                    # TODO: currently builder also calls torch.cuda.synchronize
                    torch.cuda.synchronize() if torch.cuda.is_available() else None

                if self.cfg.profile:
                    assert isinstance(prof, profile), "Profiler is not set up correctly"
                    prof.step()
                step += 1

                self.collector.process_batch(indices, losses=losses)

                if self.checkpoint_interval and batches_done < len(self.batches):
                    # Ranks' batches hold different numbers of documents, so
                    # count them over all ranks for every rank to save together.
                    docs = torch.tensor(len(indices), device=self.device)
                    if dist.is_initialized():
                        dist.all_reduce(docs, op=dist.ReduceOp.SUM)
                    docs_since_save += int(docs)
                    if docs_since_save >= self.checkpoint_interval:
                        self._save_checkpoint(batches_done, int(total_processed))
                        docs_since_save = 0

        self.collector.teardown()

        if dist.is_initialized():
            dist.all_reduce(total_processed, op=dist.ReduceOp.SUM)

        if self.rank == 0:
            torch.save(
                total_processed,
                os.path.join(self.cfg.partial_run_path, "total_processed.pt"),
            )
        self.logger.info(f"Total processed: {total_processed.item()}")

        if self.checkpoint_interval:
            dist.barrier() if dist.is_initialized() else None
            if os.path.exists(self._checkpoint_file()):
                os.remove(self._checkpoint_file())

    def _checkpoint_file(self) -> str:
        assert self.checkpoint_path is not None, "checkpoint_interval needs a path"
        return os.path.join(self.checkpoint_path, f"rank_{self.rank}.pt")

    def _save_checkpoint(self, batches_done: int, total_processed: int) -> None:
        """Save this rank's progress after ``batches_done`` batches."""
        file = self._checkpoint_file()
        os.makedirs(os.path.dirname(file), exist_ok=True)
        state = {
            "settings": self.checkpoint_settings,
            "batches_done": batches_done,
            "total_processed": total_processed,
            "collector": self.collector.state_dict(),
            "rng": rng_state(self.device),
        }

        # Every rank finishes writing before any replaces its previous save.
        torch.save(state, file + ".tmp")
        dist.barrier() if dist.is_initialized() else None
        os.replace(file + ".tmp", file)

    def _load_checkpoint(self) -> tuple[int, int]:
        """Restore this rank's saved progress, if any, returning the batches
        done and positions counted."""
        file = self._checkpoint_file()
        start, processed = 0, 0
        if os.path.exists(file):
            state = torch.load(file, map_location="cpu", weights_only=True)
            changed = [
                key
                for key, value in self.checkpoint_settings.items()
                if state["settings"].get(key) != value
            ]
            if changed:
                raise ValueError(
                    f"Cannot resume from {file}: {', '.join(changed)} changed"
                )
            self.collector.load_state_dict(state["collector"])
            set_rng_state(state["rng"], self.device)
            start, processed = state["batches_done"], state["total_processed"]
            self.logger.info(f"Resuming from batch {start} of {len(self.batches)}")

        if dist.is_initialized():
            starts: list[int | None] = [None] * self.world_size
            dist.all_gather_object(starts, start)
            if len(set(starts)) > 1:
                raise RuntimeError(
                    f"Ranks saved different batch counts: {starts}. Delete "
                    f"{self.checkpoint_path} to rerun this pass."
                )
        return start, processed


def token_losses(
    loss_fn: str, logits: Tensor, labels: Tensor, label_smoothing: float = 0.0
) -> Tensor:
    """Per-token losses ``[batch, seq]`` for ``loss_fn`` ``ce`` or ``log_odds``;
    padding labels (-100) give zero. ``label_smoothing`` only applies to ``ce``."""
    if loss_fn == "log_odds":
        # follows
        # https://github.com/MadryLab/trak/blob/main/trak/modelout_functions.py
        valid = labels != -100
        idx = labels.clamp(min=0).unsqueeze(-1)
        logits = logits.float()
        z_y = logits.gather(-1, idx).squeeze(-1)
        others = logits.scatter(-1, idx, float("-inf")).logsumexp(-1)
        return (-(z_y - others) * valid).to(logits.dtype)
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.flatten(),
        reduction="none",
        label_smoothing=label_smoothing,
    ).reshape_as(labels)


LOSS_CHUNK_NUMEL = 1 << 27
"""Logits the loss and its gradient are computed on at once (512 MB in fp32)."""


def labeled_positions(labels: Tensor) -> Tensor:
    """The positions ``labels [batch, positions]`` has a label at in any row."""
    return (labels != -100).any(0).nonzero().squeeze(-1)


def logits_at(model, run: Callable[..., Tensor], keep: Tensor) -> Tensor:
    """Logits ``[batch, len(keep), vocab]`` at positions ``keep``, where ``run``
    runs ``model`` with extra keyword arguments and returns its logits.

    Models that take ``logits_to_keep`` skip their output layer elsewhere."""
    base: Any = model.get_base_model() if isinstance(model, PeftModel) else model
    output_layer = base.get_output_embeddings()
    # A collector hooks an output layer with an adapter, and needs every position
    if (
        output_layer is None
        or isinstance(output_layer, BaseTunerLayer)
        or "logits_to_keep" not in inspect.signature(base.forward).parameters
    ):
        logits = run()
        return logits[:, keep.to(logits.device)]

    # As logits_to_keep would, but on the output layer's input's device:
    # accelerate moves a split model's arguments to its first GPU.
    def keep_positions(module, args):
        return (args[0][:, keep.to(args[0].device)], *args[1:])

    hook = output_layer.register_forward_pre_hook(keep_positions)
    try:
        return run()
    finally:
        hook.remove()


def labeled_logits(model, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Logits ``[batch, positions, vocab]`` and next-token labels ``[batch,
    positions]`` at the positions where any document of the batch has a label."""
    labels = y[:, 1:]
    keep = labeled_positions(labels)
    return logits_at(model, lambda **kw: model(x, **kw).logits, keep), labels[:, keep]


def position_chunks(logits: Tensor) -> list[slice]:
    """Slices of the positions of ``logits [..., positions, vocab]`` small enough
    to compute a loss on at once. There is always at least one."""
    step = max(1, LOSS_CHUNK_NUMEL // (logits.shape[:-2].numel() * logits.size(-1)))
    return [
        slice(start, start + step) for start in range(0, max(1, logits.size(-2)), step)
    ]


def backward_in_chunks(
    logits: Tensor,
    labels: Tensor,
    weights: Tensor | float,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
) -> Tensor:
    """Backpropagate the sum of every document's loss times its weight, and return
    the unweighted losses ``[batch]``.

    ``loss_fn`` maps logits and labels to per-token losses. It runs on a few
    positions at a time, as its softmax and gradient each take as much memory as
    the logits it is given."""
    gradient = torch.empty_like(logits)
    losses = []
    for chunk in position_chunks(logits):
        part = logits[:, chunk].detach().requires_grad_(True)
        part_losses = loss_fn(part, labels[:, chunk])
        loss = (part_losses.sum(1) * weights).sum()
        (gradient[:, chunk],) = torch.autograd.grad(loss, part)
        losses.append(part_losses.detach())
    logits.backward(gradient)
    return torch.cat(losses, dim=1).sum(1)


def fwd_bwd_factory(cfg: IndexConfig) -> Callable:
    """
    Create a forward/backward function based on the configuration.

    Args:
        cfg: IndexConfig that specifies:
            - cfg.loss_fn: "kl" for KL divergence (requires PEFT model),
              "log_odds" for the negative label log-odds, else cross-entropy.
            - cfg.loss_reduction: Either "mean" to average over tokens, or "sum" for
              summed loss.

    Returns:
        A callable fwd_bwd(model, x, y, batch) -> Tensor that performs a forward pass
        and backward pass, returning the per-sample losses.
        Args:
            model: The model to run forward/backward on.
            x: Padded input token ids tensor of shape [batch_size, seq_len].
            y: Padded label tensor of shape [batch_size, seq_len] with -100 for padding.
            batch: Original batch dict, used only for "advantage" if present.
        Returns a tensor of shape [batch_size] with one loss value per sample.
    """

    def fwd_bwd(model, x: Tensor, y: Tensor, batch: dict):
        logits, labels = labeled_logits(model, x, y)
        masks = labels != -100
        denoms = (
            masks.sum(dim=1, dtype=model.dtype) if cfg.loss_reduction == "mean" else 1.0
        )
        advantage = 1.0
        if "advantage" in batch:
            advantage = torch.tensor(batch["advantage"], device=logits.device)

        if cfg.loss_fn == "kl":
            with torch.inference_mode():
                set_peft_enabled(model, False)
                ref_lps = torch.log_softmax(labeled_logits(model, x, y)[0], dim=-1)
                set_peft_enabled(model, True)

            ft_lps = torch.log_softmax(logits, dim=-1)

            # Compute average KL across all unmasked tokens
            kls = torch.sum(ft_lps.exp() * (ft_lps - ref_lps), dim=-1)
            losses = torch.sum(kls * masks, dim=-1) / denoms * advantage
            losses.sum().backward()
        else:
            weights = advantage / denoms
            losses = weights * backward_in_chunks(
                logits,
                labels,
                weights,
                lambda logits, labels: token_losses(
                    cfg.loss_fn, logits, labels, cfg.label_smoothing
                ),
            )
        model.zero_grad()

        return losses

    return fwd_bwd


def fwd_bwd_hessian_factory(
    index_cfg: IndexConfig, hessian_cfg: HessianConfig
) -> Callable:
    def fwd_bwd_hessian(model, x: Tensor, y: Tensor, batch: dict):
        if hessian_cfg.method == "foof":
            # Activations only.
            with torch.no_grad():
                model(x)
            return None

        def loss_fn(logits: Tensor, labels: Tensor) -> Tensor:
            if hessian_cfg.use_dataset_labels:
                return token_losses(index_cfg.loss_fn, logits, labels)

            with torch.no_grad():
                probs = F.softmax(logits, dim=-1)
                sampled_tokens = torch.multinomial(
                    probs.reshape(-1, probs.size(-1)),
                    num_samples=1,
                    replacement=True,
                ).reshape_as(labels)
                del probs
                # Only positions with a dataset label get a loss, as with
                # use_dataset_labels; padding would otherwise reach real
                # positions through attention.
                sampled_tokens = sampled_tokens.masked_fill(labels == -100, -100)
            return token_losses("ce", logits, sampled_tokens)

        logits, labels = labeled_logits(model, x, y)
        denoms = (
            (labels != -100).sum(dim=1, dtype=model.dtype)
            if index_cfg.loss_reduction == "mean"
            else 1.0
        )
        # A document's gradient outer product estimates the Hessian of its
        # summed loss; dividing the gradient by sqrt(denoms) rather than denoms
        # gives the Hessian of its mean loss, which is 1/denoms times smaller.
        losses = backward_in_chunks(logits, labels, denoms**-0.5, loss_fn)
        model.zero_grad()

        return losses / denoms

    return fwd_bwd_hessian


CHUNKED_PROJECTION_INSTANTIATION_NUMEL = 1 << 27
"""Batch size of the batched global projection matrix instantiations (512 MB
in fp32)."""


def global_projection_blocks(
    identifier: str,
    m: int,
    n: int,
    dtype: torch.dtype,
    device: torch.device,
    projection_type: Literal["normal", "rademacher"] = "normal",
) -> Iterator[tuple[int, int, Tensor]]:
    """Yield the column blocks ``(start, stop, R[:, start:stop])`` of the
    ``[m, n]`` projection matrix named ``identifier``, generated on ``device``
    one block at a time so the whole matrix is never held in memory.

    The block layout depends only on ``m``, and every block is seeded from
    ``identifier`` and its start column, so the same matrix is reproduced
    whenever it is regenerated. Blocks are unscaled: apply the projection
    scale to the result (see :func:`project_global`).
    """
    cols = max(1, CHUNKED_PROJECTION_INSTANTIATION_NUMEL // m)
    for start in range(0, n, cols):
        stop = min(n, start + cols)
        block = random_matrix(
            f"{identifier}/{start}", m, stop - start, device, projection_type, dtype
        )
        yield start, stop, block


def project_global(
    identifier: str,
    P: Tensor | OuterProductGradients,
    m: int,
    projection_type: Literal["normal", "rademacher", "hadamard"] = "normal",
    projection_scale: Literal["jl", "row_norm"] = "jl",
) -> Tensor:
    """``P @ R.T`` for the ``[m, n]`` projection matrix named ``identifier``,
    where ``P`` is ``[N, n]`` or ``[N, O, W]``, streaming ``R`` in column blocks.

    Matches :func:`create_projection_matrix` in its scaling: ``jl`` divides by
    ``sqrt(m)``; ``row_norm`` divides each output column by the norm of the
    corresponding row of ``R`` (``sqrt(n)`` exactly for Rademacher entries).

    ``hadamard`` sketches each module with :func:`hadamard_project` instead.
    """
    if projection_type == "hadamard":
        if projection_scale != "jl":
            raise ValueError("Hadamard sketches only support projection_scale='jl'.")
        return hadamard_project(identifier, P, m)
    if not isinstance(P, OuterProductGradients) and P.ndim == 3:
        P = P.flatten(1)
    if isinstance(P, OuterProductGradients):
        n = P.g.shape[-1] * P.a.shape[-1]
        out = P.g.new_zeros(P.g.shape[0], m)
    else:
        n = P.shape[1]
        out = P.new_zeros(P.shape[0], m)
    row_sq = out.new_zeros(m) if projection_scale == "row_norm" else None
    for start, stop, block in global_projection_blocks(
        identifier, m, n, out.dtype, out.device, projection_type
    ):
        if isinstance(P, OuterProductGradients):
            out.add_(P.dot(block, start))
        else:
            out.addmm_(P[:, start:stop], block.T)
        if row_sq is not None:
            row_sq.add_(block.pow(2).sum(dim=1))
    if row_sq is not None:
        out.div_(row_sq.sqrt())
    else:
        out.div_(math.sqrt(m))
    return out


def create_module_projection_matrix(
    name: str,
    role: Literal["left", "right", "single"],
    m: int,
    n: int,
    dtype: torch.dtype,
    device: torch.device,
    projection_type: Literal["normal", "rademacher"],
    projection_scale: Literal["jl", "row_norm"],
    seed: int | None,
) -> Tensor:
    """Create parameter ``name``'s ``role`` projection matrix of shape [m, n]."""
    return create_projection_matrix(
        HookCollectorBase.projection_identifier(name, role, seed),
        m,
        n,
        dtype,
        device,
        projection_type,
        projection_scale,
    )


def create_projection_matrix(
    identifier: str,
    m: int,
    n: int,
    dtype: torch.dtype,
    device: torch.device,
    projection_type: Literal["normal", "rademacher"] = "normal",
    projection_scale: Literal["jl", "row_norm"] = "jl",
) -> Tensor:
    """Create a projection matrix deterministically based on identifier."""
    A = random_matrix(identifier, m, n, device, projection_type, dtype)

    if projection_scale == "row_norm":
        A /= A.norm(dim=1, keepdim=True)
    else:
        # divide by sqrt(m) to achieve variance of 1/m:
        # https://arxiv.org/html/2410.17413v1#A1.SS1.SSS2
        A /= math.sqrt(m)
    return A
