import gc
import os
from dataclasses import dataclass
from functools import partial
from typing import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor
from tqdm import tqdm

from bergson.collector.collector import HookCollectorBase
from bergson.gradients import OuterProductGradients, rotate_documents
from bergson.hessians.expert_sums import ExpertCorrections, attach_expert_sums
from bergson.hessians.sharded_computation import (
    BackgroundSaves,
    OwnerGathers,
    assign_module_owners,
    gather_batch_shapes,
    local_modules,
    owned_to_row_shards,
    restore_sums,
    save_shards,
    shard_bounds,
)
from bergson.moe import ExpertLinear
from bergson.utils.logger import get_logger
from bergson.utils.utils import (
    assert_type,
    get_device,
)


def fair_distribute_by_cost(
    key_dimensions: dict[str, int],
    world_size: int,
) -> list[list[str]]:
    """
    Distribute keys fairly across ranks based on eigendecomposition cost O(d³).

    Uses snake ordering to balance computational load while ensuring each rank
    gets the same number of keys.

    Args:
        key_dimensions: Map from key name to matrix dimension d (for [d, d] matrices)
        world_size: Number of ranks

    Returns:
        List of lists, where result[rank] contains the keys assigned to that rank.

    Raises:
        ValueError: If number of keys is not divisible by world_size.
    """

    # Sort by cost (d³) in descending order for greedy assignment
    sorted_keys = sorted(
        key_dimensions.keys(),
        key=lambda k: key_dimensions[k] ** 3,
        reverse=True,
    )

    # Snake ordering: distribute to balance costs
    # Round 0: assign to ranks 0, 1, 2, ..., w-1
    # Round 1: assign to ranks w-1, w-2, ..., 0
    # This mimics tournament seeding and tends to balance total costs
    result: list[list[str]] = [[] for _ in range(world_size)]

    for i, key in enumerate(sorted_keys):
        round_num = i // world_size
        pos_in_round = i % world_size

        if round_num % 2 == 0:
            # Forward direction
            rank = pos_in_round
        else:
            # Reverse direction
            rank = world_size - 1 - pos_in_round

        result[rank].append(key)

    return result


@dataclass(kw_only=True)
class LambdaCollector(HookCollectorBase):
    """
    Computes eigenvalue corrections for EKFAC (Eq. 20 from paper).

    Transforms activations and gradients using precomputed eigenvectors,
    then computes outer products for diagonal correction terms.

    Distributed, each module belongs to the rank that owned its covariances,
    which takes its full eigenvectors from ``eigenvectors`` or joins them from
    every rank's shard. Every rank keeps the eigenvectors and corrections of the
    modules in ``local``, from their owners, summing its own positions and
    sending the sums to the owners at teardown; owners receive every rank's
    positions for the other modules each step. Teardown saves the usual row
    shards.

    In one process, the corrections of the modules in ``local`` stay on the
    device; the others are summed on the CPU, moved to the device and back at
    every step.
    """

    path: str
    eigen_path: str | None = None
    """Override read location for eigvecs; defaults to ``self.path``."""

    output_subdir: str = "eigenvalue_correction_sharded"
    """Subdir under ``self.path`` to write lambda shards into."""

    dtype: torch.dtype = torch.float32
    """Accumulation dtype for the eigenvalue corrections. Activations,
    gradients, and eigenvectors are cast to this before the rotation and
    squared accumulation, and shards are saved in it."""

    num_documents: int = 1
    """Divides the summed corrections into a mean over documents."""

    eigenvectors: tuple[dict[str, Tensor], dict[str, Tensor]] | None = None
    """The activation and gradient eigenvectors of the modules this rank owns,
    in full, as returned by :func:`eigendecompose_owned`. Read from the shard
    files when not given."""

    local_bytes: float = 0
    """Bytes of eigenvectors and corrections each rank may keep, smallest
    modules first; in one process, bytes of corrections kept on the device."""

    max_gather_bytes: int = 0

    saves: BackgroundSaves | None = None
    """Thread the shards are saved on; without one, teardown saves them
    before it returns."""

    def setup(self) -> None:
        """Load eigenvectors and initialize storage."""
        self.device = get_device(self.rank)

        eigen_src = self.eigen_path or self.path

        # Initialize accumulators
        self.eigenvalue_corrections = {}
        self.transformed_a_cache = {}
        # Activations rotated in the backward pass, apart from the ones sent to be
        # rotated because an earlier batch's rows may still be on their way.
        self.a_cache: dict[str, Tensor] = {}
        self.correction_shapes = {
            name: (out_dim, in_dim + collect_bias)
            for name, (_, (out_dim, in_dim), collect_bias) in self.target_info.items()
        }
        # Each module's owning rank; None in a single process.
        self.owners: dict[str, int] | None = None

        if dist.is_initialized():
            self._setup_owned(eigen_src)
            return

        if self.eigenvectors is not None:
            self.eigen_a, self.eigen_g = (
                {k: v.to(self.device, self.dtype) for k, v in vectors.items()}
                for vectors in self.eigenvectors
            )
        else:
            self.eigen_a = load_file(
                os.path.join(
                    eigen_src,
                    f"eigen_activation_sharded/shard_{self.rank}.safetensors",
                ),
                device=self.device,
            )
            self.eigen_g = load_file(
                os.path.join(
                    eigen_src, f"eigen_gradient_sharded/shard_{self.rank}.safetensors"
                ),
                device=self.device,
            )
            # Cast eigenvectors once so the rotations run in the accumulation dtype.
            self.eigen_a = {k: v.to(self.dtype) for k, v in self.eigen_a.items()}
            self.eigen_g = {k: v.to(self.dtype) for k, v in self.eigen_g.items()}

        itemsize = torch.empty((), dtype=self.dtype).element_size()
        self.local = local_modules(
            {name: o * i * itemsize for name, (o, i) in self.correction_shapes.items()},
            self.local_bytes,
        )
        for name in self.local:
            self.eigenvalue_corrections[name] = torch.zeros(
                self.correction_shapes[name], device=self.device, dtype=self.dtype
            )

    def _setup_owned(self, eigen_src: str) -> None:
        """Load the full eigenvectors of the modules this rank owns, joining the
        row shards every rank wrote unless they were passed in."""
        self.owners = assign_module_owners(self.target_info, self.world_size)
        owned = [name for name, owner in self.owners.items() if owner == self.rank]
        self.gathers = OwnerGathers(max_gather_bytes=self.max_gather_bytes)
        self._batch_shapes: list[list[int]] | None = None

        def load(subdir: str) -> dict[str, Tensor]:
            files = [
                os.path.join(eigen_src, subdir, f"shard_{rank}.safetensors")
                for rank in range(self.world_size)
            ]
            full: dict[str, list[Tensor]] = {name: [] for name in owned}
            for path in files:
                with safe_open(path, framework="pt", device="cpu") as f:
                    for name in owned:
                        full[name].append(f.get_tensor(name))
            return {
                name: torch.cat(rows).to(self.device, self.dtype)
                for name, rows in full.items()
            }

        if self.eigenvectors is not None:
            self.eigen_a, self.eigen_g = (
                {name: vectors[name].to(self.device, self.dtype) for name in owned}
                for vectors in self.eigenvectors
            )
        else:
            self.eigen_a = load("eigen_activation_sharded")
            self.eigen_g = load("eigen_gradient_sharded")
        itemsize = torch.empty((), dtype=self.dtype).element_size()
        self.local = local_modules(
            {
                name: (i**2 + o**2 + o * i) * itemsize
                for name, (o, i) in self.correction_shapes.items()
            },
            self.local_bytes,
        )
        # The owners send the kept modules' eigenvectors to every rank
        for name in sorted(self.local):
            owner = self.owners[name]
            o, i = self.correction_shapes[name]
            for vectors, size in ((self.eigen_a, i), (self.eigen_g, o)):
                if owner != self.rank:
                    vectors[name] = torch.empty(
                        size, size, device=self.device, dtype=self.dtype
                    )
                dist.broadcast(vectors[name], src=owner)
        # Every owned module has a correction to send at teardown, even one whose
        # hooks never ran.
        self.eigenvalue_corrections = {
            name: torch.zeros(
                self.correction_shapes[name], device=self.device, dtype=self.dtype
            )
            for name in {*owned, *self.local}
        }

    def with_batch(
        self,
        collection_mask: Tensor | None = None,
        spans: tuple[Tensor, Tensor] | None = None,
    ):
        super().with_batch(collection_mask, spans)
        if self.owners is not None and collection_mask is not None:
            # Every module but a fused MoE expert sees the batch's [N, S]
            self._batch_shapes = gather_batch_shapes(
                *collection_mask.shape, device=collection_mask.device
            )
        return self

    def batch_experts(self) -> set[str]:
        batched = attach_expert_sums(self, ExpertCorrections)
        if self.owners is None:
            for name in batched - self.eigenvalue_corrections.keys():
                self.eigenvalue_corrections[name] = torch.zeros(
                    self.correction_shapes[name], dtype=self.dtype
                )
        return batched

    def _send_rotated(
        self,
        module: nn.Module,
        x: Tensor,
        eigenvectors: dict[str, Tensor],
        then: Callable[[list[Tensor]], None],
    ):
        """Send every rank's ``x`` [N, S, D] to ``module``'s owner, which calls
        ``then`` with them rotated by its eigenvectors, one [N_r, S_r, D] tensor
        per rank."""
        assert self.owners is not None
        name = assert_type(str, module._name)
        shapes = self._batch_shapes
        if shapes is None or isinstance(module, ExpertLinear):
            shapes = gather_batch_shapes(*x.shape[:2], device=x.device)
        rows = max(n * s for n, s in shapes)

        # Rows of one document may span transfers. Put them back in order
        # before taking the outer product and squaring the document gradient.
        parts: list[Tensor] = []

        def rotate(stacked: Tensor, part: slice):
            rotated = stacked.to(self.dtype) @ eigenvectors[name]
            count = part.stop - part.start
            if count == rows:
                then(
                    [
                        rotated[r * rows : r * rows + n * s].view(n, s, -1)
                        for r, (n, s) in enumerate(shapes)
                    ]
                )
                return

            if not parts:
                parts.extend(
                    rotated.new_empty(n * s, rotated.size(1)) for n, s in shapes
                )
            for dest, src in zip(parts, rotated.split(count)):
                target = dest[part]
                target.copy_(src[: len(target)])
            if part.stop == rows:
                then([t.unflatten(0, (n, s)) for t, (n, s) in zip(parts, shapes)])

        flat = x.flatten(0, 1)
        for part in self.gathers.chunks(rows, flat.size(1) * x.element_size()):
            self.gathers.send(
                flat[part],
                part.stop - part.start,
                self.owners[name],
                partial(rotate, part=part),
            )

    def _sends_gradients(self, module: nn.Module) -> bool:
        """Whether ``module``'s owner gets each document's gradient instead of
        its rows: when the [O, I] gradients of a batch's documents take fewer
        elements than its rows of activations and gradients, as for a LoRA
        matrix. Every rank decides alike from the batch's shapes."""
        if self._batch_shapes is None or isinstance(module, ExpertLinear):
            return False
        name = assert_type(str, module._name)
        o, i = self.correction_shapes[name]
        docs = max(n for n, _ in self._batch_shapes)
        rows = max(n * s for n, s in self._batch_shapes)
        return docs * o * i < rows * (o + i)

    def forward_hook(self, module: nn.Module, a: Tensor) -> None:
        """Transform activations using eigenvectors and cache."""
        name = assert_type(str, module._name)
        # a shape: [N, S, I]

        # Augment with a ones column to match the [I+1, I+1] activation
        # covariance eigenvectors computed when the bias gradient is collected.
        if module._collect_bias:
            a = torch.cat([a, a.new_ones(*a.shape[:-1], 1)], dim=-1)  # [N, S, I+1]

        if self.owners is None or name in self.local or self._sends_gradients(module):
            # Kept for the backward hook, which rotates it or the gradient
            self.a_cache[name] = a
            return
        self._send_rotated(
            module,
            a,
            self.eigen_a,
            lambda rotated: self.transformed_a_cache.__setitem__(name, rotated),
        )

    def _correction(self, name: str, a: Tensor, g: Tensor) -> Tensor:
        """Every document's rotated gradient, squared and summed [O, I], from its
        activations ``a`` [N, S, I] and gradients ``g`` [N, S, O]."""
        grads = OuterProductGradients(g.to(self.dtype), a.to(self.dtype))
        rotated = grads.rotate(self.eigen_g[name], self.eigen_a[name])
        return rotated.square_().sum(0)

    def backward_hook(self, module: nn.Module, g: Tensor) -> None:
        """Transform gradients and compute eigenvalue corrections."""
        name = assert_type(str, module._name)
        # g shape: [N, S, O]

        if name in self.local:
            self.eigenvalue_corrections[name].add_(
                self._correction(name, self.a_cache.pop(name), g)
            )
            return
        if self.owners is not None and self._sends_gradients(module):
            a = self.a_cache.pop(name)
            docs = max(n for n, _ in assert_type(list, self._batch_shapes))
            row_bytes = g.size(-1) * a.size(-1) * self.dtype.itemsize

            def rotate_and_correct(stacked: Tensor):
                # A rotation also needs temporary matrices the size of its input.
                # Use one rank's budget, leaving small rotations in one call.
                block = self.gathers.rows_per_rank(len(stacked), row_bytes)
                for chunk in stacked.split(block):
                    rotated = rotate_documents(
                        chunk, self.eigen_g[name], self.eigen_a[name]
                    )
                    self.eigenvalue_corrections[name].add_(rotated.square_().sum(0))
                    del rotated

            for part in self.gathers.chunks(docs, row_bytes):
                # Form only the current documents' gradients on the sender.
                grads = torch.einsum(
                    "N S O, N S I -> N O I",
                    g[part].to(self.dtype),
                    a[part].to(self.dtype),
                )
                self.gathers.send(
                    grads, part.stop - part.start, self.owners[name], rotate_and_correct
                )
                del grads
            return
        if self.owners is not None:

            def correct(rotated_g: list[Tensor]):
                # The activations were sent first, so they have arrived
                rotated_a = self.transformed_a_cache.pop(name)
                # Square each document's rotated gradient and sum, as below.
                for a_r, g_r in zip(rotated_a, rotated_g):
                    block = len(a_r)
                    if self.max_gather_bytes:
                        row_bytes = a_r.size(-1) * g_r.size(-1) * self.dtype.itemsize
                        block = max(1, self.max_gather_bytes // row_bytes)
                    for a, grad in zip(a_r.split(block), g_r.split(block)):
                        rotated = torch.einsum("N S I, N S O -> N O I", a, grad)
                        self.eigenvalue_corrections[name].add_(rotated.square_().sum(0))
                        del rotated

            self._send_rotated(module, g, self.eigen_g, correct)
            return

        # Summed on the CPU, past the device's budget
        correction = self._correction(name, self.a_cache.pop(name), g)
        if name not in self.eigenvalue_corrections:
            self.eigenvalue_corrections[name] = correction.to(device="cpu")
        else:
            self.eigenvalue_corrections[name] = self.eigenvalue_corrections[name].to(
                device=self.device
            )
            self.eigenvalue_corrections[name].add_(correction)
            self.eigenvalue_corrections[name] = self.eigenvalue_corrections[name].to(
                device="cpu", non_blocking=False
            )

    def state_dict(self) -> dict:
        """The running corrections this rank holds, so an interrupted pass can
        resume."""
        if self.owners is not None:
            # The owners' sums lack the rows of gathers still on their way.
            self.gathers.flush()
        return {"eigenvalue_corrections": self.eigenvalue_corrections}

    def load_state_dict(self, state: dict) -> None:
        """Restore corrections saved by :meth:`state_dict`."""
        saved = state["eigenvalue_corrections"]
        if self.owners is not None:
            restore_sums("eigenvalue_corrections", saved, self.eigenvalue_corrections)
            return
        # A single process keeps the corrections of the modules in ``local`` on
        # the device and creates the others, on the CPU, the first time their
        # hooks run.
        if not saved.keys() <= self.target_info.keys():
            raise ValueError("Saved eigenvalue_corrections modules do not match")
        for name, tensor in saved.items():
            device = self.device if name in self.local else "cpu"
            self.eigenvalue_corrections[name] = tensor.to(device, self.dtype)

    def process_batch(self, indices: list[int], **kwargs) -> None:
        """No per-batch processing needed for lambda collection."""
        pass

    def teardown(self) -> None:
        """Save eigenvalue corrections to disk."""
        if self.owners is not None:
            self.gathers.flush()
            for name in sorted(self.local):
                owner = self.owners[name]
                dist.reduce(self.eigenvalue_corrections[name], dst=owner)
                if owner != self.rank:
                    del self.eigenvalue_corrections[name]
        output_path = os.path.join(self.path, self.output_subdir)
        os.makedirs(output_path, exist_ok=True)

        # The eigenvectors are no longer needed; free them before the transfers.
        self.eigen_a.clear()
        self.eigen_g.clear()
        corrections = self.eigenvalue_corrections
        if self.owners is not None:
            corrections = owned_to_row_shards(
                corrections,
                self.correction_shapes,
                self.owners,
                self.dtype,
                self.device,
            )
        save_shards(
            {k: (v / self.num_documents).cpu() for k, v in corrections.items()},
            os.path.join(output_path, f"shard_{self.rank}.safetensors"),
            self.saves,
        )
        self.transformed_a_cache.clear()
        self.eigenvalue_corrections.clear()


def _compute_full_matrix(
    name: str,
    shard_path: str | os.PathLike,
    rank: int,
    world_size: int,
) -> Tensor:
    """
    Load a full matrix from sharded covariance files.
    Needed to compute eigendecomposition.
    """
    files = os.listdir(shard_path)
    assert (
        len(files) == world_size
    ), f"Expected {world_size} shards, found {len(files)} in {shard_path}"

    device = get_device(rank)
    full_matrix = None

    if world_size == 1:
        full_path_rank = os.path.join(shard_path, "shard_0.safetensors")
        with safe_open(full_path_rank, framework="pt", device=device) as f:
            full_matrix = f.get_tensor(name)
    else:
        full_matrix_list = []
        for shard_id in range(world_size):
            shard_path_rank = os.path.join(shard_path, f"shard_{shard_id}.safetensors")
            with safe_open(shard_path_rank, framework="pt", device=device) as f:
                local_matrix = f.get_tensor(name)

            full_matrix_list.append(local_matrix)

        # Concatenate all shards to form the full matrix
        full_matrix = torch.cat(full_matrix_list, dim=0)

    return full_matrix


def _eigh(
    key: str, matrix: Tensor, total_processed: Tensor, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    """Eigenvalues and eigenvectors of ``matrix / total_processed``, computed in
    fp64 on ``total_processed``'s device and returned there in ``dtype``."""
    matrix_normalized = matrix.to(total_processed.device, torch.float64)
    # Free the caller's copy early when it passed the only reference.
    del matrix
    matrix_normalized = matrix_normalized + matrix_normalized.T
    matrix_normalized.div_(2 * total_processed)

    if not torch.isfinite(matrix_normalized).all():
        raise ValueError(
            f"Covariance matrix for {key} contains NaNs or Infs. "
            "Consider using fp32."
        )

    try:
        eigenvalues, eigenvectors = torch.linalg.eigh(matrix_normalized)
    except Exception as e:
        raise RuntimeError(f"Eigendecomposition failed for {key}") from e

    del matrix_normalized
    return eigenvalues.to(dtype), eigenvectors.to(dtype).contiguous()


def _module_count(
    key: str, total_processed: Tensor, num_positions: dict[str, int] | None
) -> Tensor:
    """The number of positions ``key``'s covariances summed, on
    ``total_processed``'s device. An expert no position was routed to has zero
    covariances, so its count is clamped to one rather than dividing by zero."""
    if num_positions is None:
        return total_processed
    return torch.tensor(max(num_positions[key], 1), device=total_processed.device)


def eigendecompose_owned(
    covariances: dict[str, Tensor],
    total_processed: int | Tensor,
    dtype: torch.dtype,
    num_positions: dict[str, int] | None = None,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Eigendecompose the covariances this rank owns, in full, from memory. No
    rank waits for another, so do this for the activations and the gradients
    before :func:`save_eigenvectors`: a rank can own mostly modules whose large
    side is the same one.

    Each covariance is divided by its module's entry in ``num_positions``, the
    positions it summed, when given, else by ``total_processed``. The two differ
    for an MoE expert, which only sums the positions routed to it.

    Returns the eigenvectors and eigenvalues of those modules in ``dtype``, on
    this rank's device. Empties ``covariances`` as it goes, so each covariance is
    freed once its eigenvectors exist.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    device = get_device(rank)
    total_processed = torch.as_tensor(total_processed, device=device)

    eigenvectors: dict[str, Tensor] = {}
    eigenvalues: dict[str, Tensor] = {}
    for key in tqdm(
        list(covariances),
        desc=f"Rank {rank}: Computing eigenvectors",
        position=rank,
        leave=False,
    ):
        count = _module_count(key, total_processed, num_positions)
        values, vectors = _eigh(key, covariances.pop(key), count, dtype)
        eigenvectors[key] = vectors
        eigenvalues[key] = values
    return eigenvectors, eigenvalues


def save_eigenvectors(
    eigenvectors: dict[str, Tensor],
    eigenvalues: dict[str, Tensor],
    shapes: dict[str, tuple[int, ...]],
    owners: dict[str, int] | None,
    output_path: str,
    dtype: torch.dtype,
    saves: BackgroundSaves | None = None,
) -> dict[str, Tensor]:
    """Save this rank's row shard of every module's eigenvectors to ``output_path``
    in ``dtype``, the layout :func:`compute_eigendecomposition` writes, on
    ``saves``' thread when given.

    ``eigenvectors`` and ``eigenvalues`` are those :func:`eigendecompose_owned`
    returned. ``owners`` maps every module in ``shapes`` to its rank, or is ``None``
    in a single process. Returns this rank's row shard of every module's
    eigenvalues on the CPU."""
    rank = dist.get_rank() if owners is not None else 0
    device = get_device(rank)
    shards = eigenvectors
    value_shards = {key: values.cpu() for key, values in eigenvalues.items()}
    if owners is not None:
        shards = owned_to_row_shards(eigenvectors, shapes, owners, dtype, device)
        value_shards = owned_to_row_shards(
            eigenvalues,
            {key: shape[:1] for key, shape in shapes.items()},
            owners,
            dtype,
            device,
        )

    os.makedirs(output_path, exist_ok=True)
    save_shards(shards, os.path.join(output_path, f"shard_{rank}.safetensors"), saves)
    get_logger().info(f"Saved eigenvectors to {output_path}")
    return value_shards


def compute_eigendecomposition(
    covariance_path: str,
    total_processed: int | Tensor,
    num_positions: dict[str, int] | None = None,
) -> dict[str, Tensor]:
    """
    Compute eigendecomposition from covariance matrices (Eq. 18 from paper).

    The function discovers keys from shard metadata (fast, no tensor loading).
    Keys are distributed across workers, and full matrices are reconstructed
    via _compute_full_matrix(). Output sharding is inferred from the
    eigenvector shapes.

    Args:
        covariance_path: Full path to the covariance sharded directory.
        total_processed: Number of samples used to compute covariance.
        num_positions: Positions each module's covariances summed, as in
            :func:`eigendecompose_owned`, when they differ from
            ``total_processed``.

    Returns:
        Per-key eigenvalue shards (rows per shard_bounds) on CPU. The
        eigenvectors are written to disk; the eigenvalues are returned so
        callers (e.g. `save_uncorrected_eigenvalues`) can use them without
        reloading.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    device = get_device(rank)

    # Handle total_processed as tensor if needed
    if isinstance(total_processed, int):
        total_processed = torch.tensor(total_processed, device=device)
    else:
        total_processed = total_processed.to(device)

    # Discover keys and dimensions from shard metadata
    first_shard_path = os.path.join(covariance_path, "shard_0.safetensors")
    with safe_open(first_shard_path, framework="pt") as f:
        all_keys = list(f.keys())
        original_dtype = f.get_tensor(all_keys[0]).dtype
        # Get dimensions for fair distribution (columns not sharded, shape[-1]=d)
        key_dimensions = {key: f.get_tensor(key).shape[-1] for key in all_keys}

    # Distribute keys fairly based on O(d³) eigendecomposition cost
    all_assignments = fair_distribute_by_cost(key_dimensions, world_size)
    keys_for_this_rank = all_assignments[rank]

    covariance_eigenvectors: dict[str, Tensor] = {}
    covariance_eigenvalues: dict[str, Tensor] = {}

    for key in tqdm(
        keys_for_this_rank,
        disable=False,
        desc=f"Rank {rank}: Computing eigenvectors",
        position=rank,
        leave=False,
    ):
        matrix = _compute_full_matrix(
            name=key,
            shard_path=covariance_path,
            rank=rank,
            world_size=world_size,
        )

        count = _module_count(key, total_processed, num_positions)
        eigenvalues, eigenvectors = _eigh(key, matrix, count, original_dtype)
        del matrix
        covariance_eigenvectors[key] = eigenvectors.cpu()
        covariance_eigenvalues[key] = eigenvalues.cpu()

    covariance_eigenvectors = _gather_and_shard_along_dim_0(
        input_dict=covariance_eigenvectors,
        full_shape_per_key={k: (m, m) for k, m in key_dimensions.items()},
        dtype=original_dtype,  # type: ignore
        rank=rank,
        world_size=world_size,
        device=device,
    )
    covariance_eigenvalues = _gather_and_shard_along_dim_0(
        input_dict=covariance_eigenvalues,
        full_shape_per_key={k: (m,) for k, m in key_dimensions.items()},
        dtype=original_dtype,  # type: ignore
        rank=rank,
        world_size=world_size,
        device=device,
    )

    # Generic output path by adding eigen_prefix to the path
    dirname = os.path.dirname(covariance_path)
    basename = os.path.basename(covariance_path)
    output_path = os.path.join(dirname, "eigen_" + basename)

    os.makedirs(output_path, exist_ok=True)
    save_file(
        covariance_eigenvectors,
        os.path.join(output_path, f"shard_{rank}.safetensors"),
    )

    gc.collect()

    get_logger().info(f"Saved eigenvectors to {output_path}")

    return covariance_eigenvalues


def save_uncorrected_eigenvalues(
    partial_run_path: str | os.PathLike,
    eigenvalues_a: dict[str, Tensor],
    eigenvalues_g: dict[str, Tensor],
    total_processed: int | Tensor,
    rank: int,
    world_size: int,
    num_documents: int = 1,
    num_positions: dict[str, int] | None = None,
    saves: BackgroundSaves | None = None,
) -> None:
    """Take sharded eigenvalues_a and eigenvalues_g. Computes the sharded
    outer product by keeping eigenvalues_g in its sharded form and gathering
    eigenvalues_a to all ranks.

    The factor covariances are averaged over the dataset's tokens, so we scale up
    by ``total_processed`` to a sum over all tokens, then divide by
    ``num_documents`` to get the average document value. When ``num_positions``
    is given, each module's own position count, which the eigendecomposition
    averaged over, replaces ``total_processed``.
    """
    out_dir = os.path.join(str(partial_run_path), "eigenvalue_sharded")
    os.makedirs(out_dir, exist_ok=True)

    # Per-factor eigenvalues, saved to enable factored Tikhonov damping.
    # This damping method uses the individual eigenvalues of the A and G factors.
    # `factor_eig_a` holds the full activation
    # eigenvalues λ_A [I] (replicated on every rank); `factor_eig_g` holds this
    # rank's part of the row-sharded gradient eigenvalues λ_G [O].
    factor_a_dir = os.path.join(str(partial_run_path), "factor_eig_a")
    factor_g_dir = os.path.join(str(partial_run_path), "factor_eig_g")
    os.makedirs(factor_a_dir, exist_ok=True)
    os.makedirs(factor_g_dir, exist_ok=True)

    device = get_device(rank)
    # Mirror compute_eigendecomposition: keep total_processed in its native
    # dtype on the right device. PyTorch type promotion handles float * int
    # cleanly so the outer product stays in the eigenvalues' dtype rather
    # than getting upcast to float32 / float64 by an explicit .float() cast.
    if isinstance(total_processed, int):
        total_processed = torch.tensor(total_processed, device=device)
    else:
        total_processed = total_processed.to(device)

    outer_product_sharded: dict[str, Tensor] = {}
    factor_eig_a: dict[str, Tensor] = {}
    factor_eig_g: dict[str, Tensor] = {}
    for key, eigenvalue_g_shard in eigenvalues_g.items():
        eigenvalue_g_shard = eigenvalue_g_shard.to(device)
        eigenvalue_a_shard = eigenvalues_a[key].to(device)

        if world_size > 1:
            # Shards may be uneven, so sum the shard sizes to get the full dimension
            # then broadcast each rank's shard into place.
            full_dim = torch.tensor(eigenvalue_a_shard.shape[0], device=device)
            dist.all_reduce(full_dim, op=dist.ReduceOp.SUM)
            m = int(full_dim.item())

            eigenvalue_a_full = torch.empty(
                m, device=device, dtype=eigenvalue_a_shard.dtype
            )
            for rank_index in range(world_size):
                start_row, end_row = shard_bounds(m, rank_index, world_size)
                if rank_index == rank:
                    shard = eigenvalue_a_shard.contiguous()
                else:
                    shard = torch.empty(
                        end_row - start_row,
                        device=device,
                        dtype=eigenvalue_a_shard.dtype,
                    )
                dist.broadcast(shard, src=rank_index)
                eigenvalue_a_full[start_row:end_row] = shard
        else:
            eigenvalue_a_full = eigenvalue_a_shard

        count = _module_count(key, total_processed, num_positions)
        per_document = count / num_documents
        outer = torch.outer(eigenvalue_g_shard, eigenvalue_a_full) * per_document
        outer_product_sharded[key] = outer.to(device="cpu").contiguous()

        # Scale the per-factor eigenvalues by the same factor as the outer
        # product; splitting it as sqrt keeps λ_A·λ_G == outer.
        scale = per_document.to(eigenvalue_a_full.dtype).sqrt()
        factor_eig_a[key] = (eigenvalue_a_full * scale).to(device="cpu").contiguous()
        factor_eig_g[key] = (eigenvalue_g_shard * scale).to(device="cpu").contiguous()

    save_shards(
        outer_product_sharded,
        os.path.join(out_dir, f"shard_{rank}.safetensors"),
        saves,
    )
    save_shards(
        factor_eig_a, os.path.join(factor_a_dir, f"shard_{rank}.safetensors"), saves
    )
    save_shards(
        factor_eig_g, os.path.join(factor_g_dir, f"shard_{rank}.safetensors"), saves
    )

    get_logger().info(f"Saved uncorrected eigenvalues to {out_dir}")


def _gather_and_shard_along_dim_0(
    input_dict: dict[str, Tensor],
    full_shape_per_key: dict[str, tuple[int, ...]],
    dtype: torch.dtype,
    rank: int,
    world_size: int,
    device: str,
) -> dict[str, Tensor]:
    """
    Gather per-key tensors across ranks via all-reduce, then re-shard along
    dim 0. Used for both the eigenvector matrix `[m, m]` and the 1D
    eigenvalue array `[m]`.
    """
    if world_size == 1:
        return input_dict

    # Free tensors held only by reference cycles before the gathers allocate
    gc.collect()
    result_dict: dict[str, Tensor] = {}
    for key, full_shape in full_shape_per_key.items():
        if key in input_dict:
            tensor = input_dict[key].to(device=device, dtype=dtype)
        else:
            tensor = torch.zeros(full_shape, device=device, dtype=dtype)

        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

        start_row, end_row = shard_bounds(full_shape[0], rank, world_size)
        shard = tensor[start_row:end_row].contiguous()
        result_dict[key] = shard.to(device="cpu")

        del tensor

    return result_dict
