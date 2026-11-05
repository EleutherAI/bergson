import math
import socket
import threading
from collections import defaultdict, deque
from typing import Callable, Hashable, TypeVar

import safetensors.torch
import torch
import torch.distributed as dist
from jaxtyping import Float
from torch import Tensor

from bergson.utils.utils import get_device

K = TypeVar("K", bound=Hashable)


def shard_bounds(dim: int, rank: int, world_size: int) -> tuple[int, int]:
    """Range [start, end) of ``rank``'s shard of a dimension of size
    ``dim`` split across ``world_size`` ranks.

    Rank 0 takes the remainder rows when ``dim`` is not evenly divisible,
    so the shard sizes are [base + remainder, base, ..., base].
    """
    base, remainder = divmod(dim, world_size)
    if rank == 0:
        return 0, base + remainder

    start = remainder + rank * base
    return start, start + base


def assign_module_owners(
    target_info: dict[str, tuple[torch.device, torch.Size, bool]],
    world_size: int,
) -> dict[str, int]:
    """Give each module's factors to one rank, largest first onto the rank
    holding the fewest elements so far. Every rank computes the same result."""
    load = [0] * world_size

    def numel(name: str) -> int:
        _, (out_dim, in_dim), collect_bias = target_info[name]
        return (in_dim + collect_bias) ** 2 + out_dim**2

    owners = {}
    for name in sorted(target_info, key=lambda n: (-numel(n), n)):
        owner = min(range(world_size), key=load.__getitem__)
        owners[name] = owner
        load[owner] += numel(name)
    return owners


def numa_groups() -> list[list[int]]:
    """The ranks whose GPUs share a NUMA node of the same machine, in rank
    order; every rank in one group when a GPU's node can't be read."""
    node = -1
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        bus = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        try:
            with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
                node = int(f.read())
        except (OSError, ValueError):
            pass
    keys: list = [None] * dist.get_world_size()
    dist.all_gather_object(keys, (socket.gethostname(), node))
    if any(node < 0 for _, node in keys):
        return [list(range(len(keys)))]
    groups: dict = {}
    for rank, key in enumerate(keys):
        groups.setdefault(key, []).append(rank)
    return sorted(groups.values())


def numa_copies(
    sizes: dict[K, int],
    owners: dict[K, int],
    groups: list[list[int]],
    budget: float,
) -> dict[K, list[int]]:
    """For each key given a copy, the rank in each NUMA group that sums that
    group's rows: the owner in its own group and the rank at the owner's
    position in each other group. Keys are taken smallest first while each
    rank's copies fit in ``budget`` bytes. Every rank computes the same result."""
    group_of = {rank: i for i, group in enumerate(groups) for rank in group}
    used: dict[int, int] = defaultdict(int)
    copies = {}
    for key in sorted(sizes, key=lambda k: (sizes[k], k)):
        owner = owners[key]
        position = groups[group_of[owner]].index(owner)
        holders = [
            owner if i == group_of[owner] else group[position % len(group)]
            for i, group in enumerate(groups)
        ]
        others = [rank for rank in holders if rank != owner]
        if any(used[rank] + sizes[key] > budget for rank in others):
            continue
        for rank in others:
            used[rank] += sizes[key]
        copies[key] = holders
    return copies


def gather_batch_shapes(*sizes: int, device: str | torch.device) -> list[list[int]]:
    """Every rank's ``sizes`` for the current batch, in rank order."""
    local = torch.tensor(sizes, device=device, dtype=torch.int64)
    # Flat, since gloo requires the output to be a concatenation of the inputs.
    gathered = torch.empty(
        dist.get_world_size() * len(sizes), device=device, dtype=torch.int64
    )
    dist.all_gather_into_tensor(gathered, local)
    return gathered.view(dist.get_world_size(), len(sizes)).tolist()


def local_modules(sizes: dict[K, int], budget: float) -> set[K]:
    """The keys of ``sizes`` whose factors every rank keeps, smallest first
    while their sizes in bytes fit in ``budget``. Every rank computes the same
    set."""
    kept, used = set(), 0
    for name in sorted(sizes, key=lambda n: (sizes[n], n)):
        if used + sizes[name] > budget:
            break
        kept.add(name)
        used += sizes[name]
    return kept


class _AllWorks:
    """Waits for every work in a list."""

    def __init__(self, works: list):
        self.works = works

    def wait(self) -> None:
        for work in self.works:
            work.wait()


class OwnerGathers:
    """Gathers of every rank's rows to a module's owner, sent without waiting
    for them to arrive, so ranks don't stop for each other at every module.

    Each gather's ``then`` runs on the owner with the stacked rows, in the
    order the gathers were sent. At most ``max_bytes`` of rows wait at once."""

    def __init__(self, max_bytes: int = 1 << 30):
        self.max_bytes = max_bytes
        self.pending: deque = deque()
        self.bytes = 0

    def send(
        self,
        x: Tensor,
        rows: int,
        owner: int,
        then: Callable[[Tensor], None],
        ranks: list[int] | None = None,
    ) -> None:
        """Send ``x`` padded with zero rows to ``rows``, so the ranks send the
        same shape, to ``owner`` from every rank in ``ranks`` (all ranks by
        default). A subset's rows go point to point on the default process
        group, so every transfer shares one communicator."""
        padded = x.new_zeros(rows, *x.shape[1:])
        padded[: x.shape[0]] = x
        stacked = None
        rank = dist.get_rank()
        if ranks is None:
            if rank == owner:
                stacked = padded.new_empty(dist.get_world_size() * rows, *x.shape[1:])
                work = dist.gather(
                    padded, list(stacked.split(rows)), dst=owner, async_op=True
                )
            else:
                work = dist.gather(padded, dst=owner, async_op=True)
        else:
            if rank == owner:
                stacked = padded.new_empty(len(ranks) * rows, *x.shape[1:])
                parts = stacked.split(rows)
                ops = []
                for part, sender in zip(parts, ranks):
                    if sender == owner:
                        part.copy_(padded)
                    else:
                        ops.append(dist.P2POp(dist.irecv, part, sender))
            else:
                ops = [dist.P2POp(dist.isend, padded, owner)]
            works = dist.batch_isend_irecv(ops) if ops else []
            work = _AllWorks(works)
        nbytes = padded.nbytes + (stacked.nbytes if stacked is not None else 0)
        self.pending.append((work, padded, stacked, then, nbytes))
        self.bytes += nbytes
        while self.bytes > self.max_bytes and len(self.pending) > 1:
            self._finish()

    def flush(self) -> None:
        """Wait for every gather sent and run the owners' ``then``."""
        while self.pending:
            self._finish()

    def _finish(self) -> None:
        work, _, stacked, then, nbytes = self.pending.popleft()
        work.wait()
        self.bytes -= nbytes
        if stacked is not None:
            then(stacked)


def owned_to_row_shards(
    owned: dict[str, Tensor],
    shapes: dict[str, tuple[int, ...]],
    owners: dict[str, int],
    dtype: torch.dtype,
    device: str | torch.device,
    max_bytes: int = 1 << 31,
) -> dict[str, Tensor]:
    """This rank's row shard of every matrix, on the CPU, from ``owned``, the
    matrices this rank owns in full. The matrices go in groups of at most
    ``max_bytes``, each one all-to-all exchange of every owner's rows for every
    rank."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    itemsize = torch.empty((), dtype=dtype).element_size()
    shards: dict[str, Tensor] = {}

    def bounds(name: str, r: int) -> tuple[int, int]:
        return shard_bounds(shapes[name][0], r, world_size)

    def numel(name: str, r: int) -> int:
        start, end = bounds(name, r)
        return (end - start) * math.prod(shapes[name][1:])

    groups, group, group_bytes = [], [], 0
    for name, shape in shapes.items():
        nbytes = math.prod(shape) * itemsize
        if group and group_bytes + nbytes > max_bytes:
            groups.append(group)
            group, group_bytes = [], 0
        group.append(name)
        group_bytes += nbytes
    if group:
        groups.append(group)

    for group in groups:
        mine = {
            name: owned[name].to(device, dtype)
            for name in group
            if owners[name] == rank
        }
        send = [
            matrix[slice(*bounds(name, r))].flatten()
            for r in range(world_size)
            for name, matrix in mine.items()
        ]
        send_sizes = [sum(numel(name, r) for name in mine) for r in range(world_size)]
        recv_names = [
            [name for name in group if owners[name] == src] for src in range(world_size)
        ]
        recv_sizes = [sum(numel(name, rank) for name in names) for names in recv_names]
        received = torch.empty(sum(recv_sizes), device=device, dtype=dtype)
        dist.all_to_all_single(
            received,
            torch.cat(send) if send else received.new_empty(0),
            recv_sizes,
            send_sizes,
        )
        del send, mine
        received = received.cpu()
        offset = 0
        for names in recv_names:
            for name in names:
                start, end = bounds(name, rank)
                count = numel(name, rank)
                # A copy of its own, since safetensors won't save shared storage
                shards[name] = (
                    received[offset : offset + count]
                    .view(end - start, *shapes[name][1:])
                    .clone()
                )
                offset += count
    # Every shard in the order of ``shapes``, as before
    return {name: shards[name] for name in shapes}


def restore_sums(label: str, saved: dict[str, Tensor], sums: dict[str, Tensor]):
    """Copy a checkpoint's ``saved`` running sums into ``sums`` in place, so a
    fit with different modules or sharding is an error."""
    if saved.keys() != sums.keys():
        raise ValueError(f"Saved {label} modules do not match this fit")
    for name, tensor in saved.items():
        # copy_ would broadcast a single saved row into the whole sum.
        if tensor.shape != sums[name].shape:
            raise ValueError(f"Saved {label} for {name} has another shape")
        sums[name].copy_(tensor)


class BackgroundSaves:
    """Files written on a thread, so the fit goes on while the disk works.

    ``save`` serializes the tensors at once, which holds the interpreter for
    the copy, and writes the bytes on the thread, which releases it."""

    def __init__(self):
        self.threads: list[threading.Thread] = []
        self.errors: list[BaseException] = []

    def save(self, tensors: dict[str, Tensor], path: str) -> None:
        data = safetensors.torch.save(
            {k: v.cpu().contiguous() for k, v in tensors.items()}
        )

        def write():
            try:
                with open(path, "wb") as f:
                    f.write(data)
            except BaseException as e:
                self.errors.append(e)

        # Not a daemon, so a crash elsewhere leaves the file to finish
        thread = threading.Thread(target=write)
        thread.start()
        self.threads.append(thread)

    def wait(self) -> None:
        """Wait for every file, raising the first error a write hit."""
        for thread in self.threads:
            thread.join()
        self.threads.clear()
        if self.errors:
            raise self.errors[0]


def save_shards(
    tensors: dict[str, Tensor], path: str, saves: BackgroundSaves | None
) -> None:
    """Save ``tensors`` to ``path`` on ``saves``' thread, or now when none is given."""
    if saves is None:
        safetensors.torch.save_file(tensors, path)
    else:
        saves.save(tensors, path)


class ShardedMul:
    """Distributed-aware linear-algebra primitives for applying a factored Hessian:
    eigenbasis rotations and in-place eigenvalue scaling.

    Each method has a single-process fast path (``not self.dist``) operating on
    full tensors and a distributed path operating on per-rank row-shards; both
    leave every rank holding the full result. The eigenvalue *math* lives in
    :mod:`bergson.hessians.inversion`.

    Pass ``sharded=False`` when every rank holds the full factors, so each rank
    takes the single-process path even under an initialized process group.
    """

    def __init__(self, sharded: bool = True):
        self.dist = sharded and dist.is_initialized()

        self.rank = dist.get_rank() if self.dist else 0
        self.world_size = dist.get_world_size() if self.dist else 1
        self.device = torch.device(get_device(self.rank))

    def shard_bounds(self, dim: int, rank: int | None = None) -> tuple[int, int]:
        """Row range [start, end) of ``rank``'s shard (default: this rank)."""
        return shard_bounds(dim, self.rank if rank is None else rank, self.world_size)

    def _init_covariance_dict(
        self,
        activation_covariance_dict: dict,
        gradient_covariance_dict: dict,
        dtype: torch.dtype,
        target_info: dict[str, tuple[torch.device, torch.Size, bool]],
    ):
        """Initialize the covariance matrices for activations and gradients."""

        for name, (device, weight_shape, collect_bias) in target_info.items():
            # Activation covariance A^T A has shape [in_dim, in_dim], or
            # [in + 1, in + 1] when the bias is collected.
            in_dim = weight_shape[1] + (1 if collect_bias else 0)
            in_start, in_end = self.shard_bounds(in_dim)
            activation_covariance_dict[name] = torch.zeros(
                (in_end - in_start, in_dim), device=self.device, dtype=dtype
            )

            # Gradient covariance G^T G has shape [out_dim, out_dim]
            out_dim = weight_shape[0]
            out_start, out_end = self.shard_bounds(out_dim)
            gradient_covariance_dict[name] = torch.zeros(
                (out_end - out_start, out_dim), device=self.device, dtype=dtype
            )

    def _matmul(
        self,
        vector_nsa: Float[Tensor, "n s a"],
        matrix_cb: Float[Tensor, "c b"],
    ) -> Float[Tensor, "n s b"]:
        """Vector-matrix multiplication.
        - If not distributed, this does usual multiplication with a=c.
        - If distributed, assumes that c is this rank's shard of a and
        does sharded multiplication.
        """

        start, end = self.shard_bounds(vector_nsa.shape[2])
        assert matrix_cb.shape[0] == end - start, (
            f"Vector shape {vector_nsa.shape} not compatible with matrix shape "
            f"{matrix_cb.shape} and world_size {self.world_size}"
        )

        if not self.dist:
            result_nsb = torch.einsum(
                "n s c, c b-> n s b", vector_nsa.to(matrix_cb.dtype), matrix_cb
            )

        else:
            result_nsb = self._sharded_matmul(vector_nsa, matrix_cb)

        return result_nsb

    def _transpose_matmul(
        self,
        vector_nsa: Float[Tensor, "n s a"],
        matrix_cb: Float[Tensor, "c b"],
    ) -> Float[Tensor, "n s b"]:
        if not self.dist:
            result_nsb = torch.einsum(
                "n s c, b c -> n s b", vector_nsa.to(matrix_cb.dtype), matrix_cb
            )
        else:
            result_nsb = self._sharded_transpose_matmul(vector_nsa, matrix_cb)
        return result_nsb

    def global_mean(self, x_shard: Tensor, full_numel: int) -> Tensor:
        """Mean of a row-sharded tensor over its full extent.

        ``x_shard`` is this rank's row-shard; ``full_numel`` is the element count
        of the full (un-sharded) tensor. Sums locally, all-reduces when
        distributed, then divides, so every rank gets the global mean.
        """
        total = x_shard.sum()
        if self.dist:
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        return total / full_numel

    def scale_rows_in_place(
        self,
        matrix_noi: Float[Tensor, "n o i"],
        inverse_eigvals_ci: Float[Tensor, "c i"],
    ):
        """In-place scale of ``matrix_noi`` rows by ``inverse_eigvals_ci``.

        ``inverse_eigvals_ci`` is this rank's row-shard of the regularized inverse
        eigenvalues (see :func:`~bergson.hessians.inversion.eigenvalue_multiplier`).
        Non-distributed, the shard already spans all of ``o``; distributed, each
        rank's shard is broadcast and applied to its row block, so every rank ends
        with the fully-scaled ``matrix_noi``.
        """
        if not self.dist:
            matrix_noi.mul_(inverse_eigvals_ci)
        else:
            self._sharded_scale_rows_in_place(matrix_noi, inverse_eigvals_ci)

    def _sharded_scale_rows_in_place(
        self,
        matrix_noi: Float[Tensor, "n o i"],
        inverse_eigvals_ci: Float[Tensor, "c i"],
    ):
        """Sharded in-place ``matrix_noi[:, row_block_r, :] *= inverse_eigvals_r``.

        Each rank broadcasts its ``[c, i]`` row-shard of the inverse eigenvalues in
        turn; every rank multiplies that shard into the matching ``[start:end]``
        row block, so all ranks end with the fully-scaled ``matrix_noi``.
        """
        o = matrix_noi.shape[1]
        for rank_index in range(self.world_size):
            start_row, end_row = self.shard_bounds(o, rank_index)
            if rank_index == self.rank:
                shard = inverse_eigvals_ci
            else:
                shard = torch.zeros(
                    (end_row - start_row, inverse_eigvals_ci.shape[1]),
                    device=inverse_eigvals_ci.device,
                    dtype=inverse_eigvals_ci.dtype,
                )

            dist.broadcast(shard, src=rank_index)
            matrix_noi[:, start_row:end_row, :].mul_(shard)

            if self.rank != rank_index:
                del shard

    def _sharded_matmul(
        self,
        vector_nsa: Float[Tensor, "n s a"],
        matrix_cb: Float[Tensor, "c b"],
    ) -> Float[Tensor, "n s b"]:
        """
        Sharded matrix multiplication for distributed training.
        Assumes that c is this rank's shard of a (see shard_bounds).
        vector: [n, s, a]
        matrix_shard: [c, b]
        Returns: [n, s, b]
        """
        n, s, a = vector_nsa.shape
        b = matrix_cb.shape[1]

        result_nsb = torch.zeros(
            (n, s, b),
            device=vector_nsa.device,
            dtype=matrix_cb.dtype,
        )

        for rank_index in range(self.world_size):
            start_row, end_row = self.shard_bounds(a, rank_index)
            if rank_index == self.rank:
                shard_cb = matrix_cb
            else:
                shard_cb = torch.zeros(
                    (end_row - start_row, b),
                    device=matrix_cb.device,
                    dtype=matrix_cb.dtype,
                )

            dist.broadcast(shard_cb, src=rank_index)
            result_nsb += torch.einsum(
                "n s c, c b-> n s b",
                vector_nsa[..., start_row:end_row].to(shard_cb.dtype),
                shard_cb,
            )  # [B, c]
            if self.rank != rank_index:
                del shard_cb

        return result_nsb

    def _sharded_transpose_matmul(
        self,
        matrix_noi: Float[Tensor, "n o i"],
        matrix_bc: Float[Tensor, "b c"],
    ):
        """
        Sharded matrix multiplication for distributed training.
        Assumes that c is this rank's shard of i if left or of o if right
        (see shard_bounds).
        gradients: [n, o, i]
        matrix_shard: [c, b] where b=i if left or b=o if right
        Returns: [n, o, b] if left or [n, b, i] if right
        """

        x, y = (matrix_noi.shape[1], matrix_bc.shape[1])

        result_nxy = torch.zeros(
            matrix_noi.shape[0], x, y, device=matrix_noi.device, dtype=matrix_bc.dtype
        )

        for rank_index in range(self.world_size):
            start_row, end_row = self.shard_bounds(y, rank_index)
            if rank_index == self.rank:
                shard_bc = matrix_bc
            else:
                shard_bc = torch.zeros(
                    (end_row - start_row, matrix_bc.shape[1]),
                    device=matrix_bc.device,
                    dtype=matrix_bc.dtype,
                )
            dist.broadcast(shard_bc, src=rank_index)

            result_nxy[:, :, start_row:end_row].copy_(
                torch.einsum(
                    "n o i, c i -> n o c", matrix_noi.to(shard_bc.dtype), shard_bc
                )
            )

            if self.rank != rank_index:
                del shard_bc

        return result_nxy
