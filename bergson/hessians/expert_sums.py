"""Sum K-FAC's covariances and eigenvalue corrections, or documents' gradients, over
the rows of many MoE experts at once."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter
from typing import TYPE_CHECKING, Callable, Generic, Iterator, Literal, TypeVar

import torch
import torch.distributed as dist
from torch import Tensor

from bergson.hessians.sharded_computation import gather_batch_shapes
from bergson.moe import NUM_EXAMPLES_ATTR
from bergson.moe.batched_experts import (
    EXPERT_SUMS_ATTR,
    MAX_ELEMENTS,
    ExpertLayer,
    group_by_size,
)

if TYPE_CHECKING:
    from bergson.collector.gradient_collectors import GradientCollector
    from bergson.hessians.eigenvectors import LambdaCollector
    from bergson.hessians.kfac import CovarianceCollector

C = TypeVar("C", bound="CovarianceCollector | LambdaCollector | GradientCollector")


def runs(starts: Tensor, sizes: Tensor, total: int) -> Tensor:
    """Concatenate ``arange(start, start + size)`` over ``starts`` and ``sizes``,
    which sum to ``total``."""
    first = starts - (sizes.cumsum(0) - sizes)
    return torch.repeat_interleave(first, sizes, output_size=total) + torch.arange(
        total, device=starts.device
    )


def add_grams(outs: list[Tensor], x: Tensor, block: int = 1024) -> None:
    """Add the upper triangle of ``x[i]^T @ x[i]`` to each ``outs[i]``, the
    batched :func:`bergson.hessians.kfac.add_gram`."""
    dtype = outs[0].dtype
    half = (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and dtype == torch.float32
    )
    if not half:
        x = x.to(dtype)
    for start in range(0, x.shape[2], block):
        end = min(start + block, x.shape[2])
        left, right = x[:, :, start:end].mT, x[:, :, start:]
        products = (
            torch.bmm(left, right, out_dtype=dtype) if half else torch.bmm(left, right)
        )
        torch._foreach_add_(
            [out[start:end, start:] for out in outs], list(products.unbind())
        )


def document_gradients(
    a: Tensor, g: Tensor, starts: Tensor, sizes: Tensor
) -> Iterator[tuple[list[int], Tensor]]:
    """Yield the gradients [k, O, I] of a few documents at a time, with their
    indices. Document ``i`` sums the outer products of the ``sizes[i]`` rows of
    ``g`` [R, O] and ``a`` [R, I] from ``starts[i]``, and is skipped if it has
    none. ``starts`` and ``sizes`` are on the CPU."""
    device, out_dim, in_dim = a.device, g.shape[1], a.shape[1]
    for documents, longest in group_by_size(
        sizes.tolist(),
        max(1, MAX_ELEMENTS // (out_dim * in_dim)),
        MAX_ELEMENTS // max(out_dim, in_dim),
    ):
        column = torch.arange(longest, device=device)
        real = column < sizes[documents].to(device).unsqueeze(1)
        first = starts[documents].to(device).unsqueeze(1)
        index = torch.where(real, first + column, 0)
        g_rows = g[index].masked_fill_(~real.unsqueeze(-1), 0)
        yield documents, torch.bmm(g_rows.mT, a[index])


def rows_first(
    counts: Tensor, out_dim: int, in_dim: int
) -> tuple[list[bool], list[bool]]:
    """Whether each name's activation rows, and its gradient rows, are cheaper to
    rotate than the gradients formed from them. ``counts`` [names, documents].

    Rotating R activation rows costs R I^2, and rotating D documents' [O, I]
    gradients instead D O I^2. Likewise R O^2 or D I O^2 for the gradient rows."""
    rows, num_nonzero = counts.sum(1).tolist(), counts.count_nonzero(1).tolist()
    a_first = [r <= d * out_dim for r, d in zip(rows, num_nonzero)]
    g_first = [r <= d * in_dim for r, d in zip(rows, num_nonzero)]
    return a_first, g_first


class RoutedCounts:
    """Every rank's number of rows to sum for each expert and document,
    [ranks, experts, documents]. Only this rank's if not ``gather``."""

    def __init__(
        self,
        documents: Tensor,
        experts: Tensor,
        summed: Tensor | None,
        shape: tuple[int, int],
        gather: bool = True,
    ):
        num_experts, num_documents = shape
        # The rows that aren't summed are counted in a last column.
        columns = num_documents + 1
        if summed is not None:
            documents = documents.where(summed, num_documents)
        local = torch.bincount(
            experts * columns + documents, minlength=num_experts * columns
        )
        self.rank, world_size, self.work = 0, 1, None
        self.gathered = local
        if gather and dist.is_initialized():
            self.rank, world_size = dist.get_rank(), dist.get_world_size()
            self.gathered = local.new_empty(world_size * len(local))
            # Read in the backward pass, so the forward pass needn't wait for it
            self.work = dist.all_gather_into_tensor(self.gathered, local, async_op=True)
        self.shape = (world_size, num_experts, columns)
        self._routed: Tensor | None = None

    def routed(self) -> Tensor:
        if self._routed is None:
            if self.work is not None:
                self.work.wait()
            self._routed = self.gathered.cpu().view(self.shape)
        return self._routed

    @property
    def summed(self) -> Tensor:
        """The counts, on the CPU."""
        return self.routed()[:, :, :-1]

    def group_sizes(self) -> list[int]:
        """The most rows any rank routed to each expert, summed or not."""
        return self.routed().sum(2).amax(0).tolist()


class CollectorExpertSums(ABC, Generic[C]):
    """Takes the rows of one MoE layer's experts from
    :func:`bergson.moe.batched_experts.run_experts`."""

    def __init__(self, layer: ExpertLayer, collector: C):
        self.layer = layer
        self.collector = collector
        self.has_targets = any(
            name in collector.target_info
            for names in layer.names.values()
            for name in names
        )

    def collected(self) -> Tensor | None:
        return None

    @abstractmethod
    def begin(
        self, documents: Tensor, tokens: Tensor, experts: Tensor, summed: Tensor | None
    ) -> RoutedCounts: ...

    def add(
        self,
        which: str,
        experts: list[int],
        a: Tensor,
        g: Tensor,
        counts: RoutedCounts,
    ) -> None:
        targets = self.collector.target_info
        names = [self.layer.names[which][e] for e in experts]
        chosen = [i for i, name in enumerate(names) if name in targets]
        if not chosen:
            return
        if len(chosen) < len(names):
            a, g = a[chosen], g[chosen]
            names, experts = [names[i] for i in chosen], [experts[i] for i in chosen]
        if targets[names[0]][2]:
            a = with_ones(a)
        self.add_rows(names, a, g, counts.summed[:, experts], counts.rank)

    @abstractmethod
    def add_rows(
        self, names: list[str], a: Tensor, g: Tensor, counts: Tensor, rank: int
    ) -> None:
        """Sum the rows of the modules ``names``, activations ``a`` [names, width,
        I] and gradients ``g`` [names, width, O]. ``counts`` [ranks, names,
        documents] are every rank's rows to sum, which come first."""


def exchange_rows(
    collector: CovarianceCollector | LambdaCollector,
    names: list[str],
    x: Tensor,
    counts: Tensor,
    then: Callable[[list[str], Tensor, Tensor], None],
) -> None:
    """Send every rank's rows of the expert projections ``names`` to their
    owners.

    ``x`` [names, width, D] holds this rank's rows, and ``counts`` [ranks, names,
    documents] every rank's number of them, ordered by document. Each owner calls
    ``then`` with its names, their rows from all ranks [names, width, D] padded
    with zeros, and those rows' counts [names, ranks * documents]."""
    if not counts.any():
        return
    assert collector.owners is not None
    rank, world_size = collector.rank, collector.world_size
    device, width, dim = x.device, x.shape[1], x.shape[2]
    owners = [collector.owners[name] for name in names]
    order = sorted(range(len(names)), key=owners.__getitem__)
    mine = [i for i in order if owners[i] == rank]
    totals = counts.sum(2)  # [ranks, names]

    sizes = totals[rank, order]
    packed = runs(
        (torch.tensor(order) * width).to(device), sizes.to(device), int(sizes.sum())
    )
    send_sizes = [
        sum(int(totals[rank, i]) for i in order if owners[i] == r)
        for r in range(world_size)
    ]
    recv_sizes = totals[:, mine].sum(1).tolist()

    def unpack(received: Tensor):
        # Received by rank, then name: put each name's rows from all ranks together.
        sizes = totals[:, mine]  # [ranks, mine]
        starts = (sizes.flatten().cumsum(0) - sizes.flatten()).view_as(sizes)
        num_rows = int(sizes.sum())
        source = runs(
            starts.mT.flatten().to(device), sizes.mT.flatten().to(device), num_rows
        )
        per_name = sizes.sum(0)
        joined = int(per_name.max())
        target = runs(
            (torch.arange(len(mine)) * joined).to(device),
            per_name.to(device),
            num_rows,
        )
        rows = received.new_zeros(len(mine) * joined, dim)
        rows[target] = received[source]
        then(
            [names[i] for i in mine],
            rows.view(len(mine), joined, dim),
            counts[:, mine].transpose(0, 1).flatten(1),
        )

    collector.gathers.exchange(x.flatten(0, 1)[packed], send_sizes, recv_sizes, unpack)


def zero_unsummed(x: Tensor, sizes: Tensor) -> Tensor:
    """``x`` [experts, width, D] with each expert's rows past its ``sizes`` zeroed."""
    column = torch.arange(x.shape[1], device=x.device)
    unsummed = column >= sizes.to(x.device).unsqueeze(1)
    return x.masked_fill(unsummed.unsqueeze(-1), 0)


def with_ones(x: Tensor) -> Tensor:
    """``x`` with a ones column, for modules whose bias gradient is collected."""
    return torch.cat([x, x.new_ones(*x.shape[:-1], 1)], dim=-1)


class ExpertCovariances(CollectorExpertSums["CovarianceCollector"]):
    """Adds the experts' covariances to a :class:`CovarianceCollector`'s."""

    def collected(self) -> Tensor | None:
        mask = self.collector._current_collection_mask
        return None if mask is None else mask.flatten()

    def begin(
        self, documents: Tensor, tokens: Tensor, experts: Tensor, summed: Tensor | None
    ) -> RoutedCounts:
        # Covariances sum over positions, whichever documents they are in.
        shape = (len(self.layer.names["up"]), 1)
        return RoutedCounts(torch.zeros_like(documents), experts, summed, shape)

    def add_rows(
        self, names: list[str], a: Tensor, g: Tensor, counts: Tensor, rank: int
    ) -> None:
        collector = self.collector
        sizes = counts[rank, :, 0]
        for name, size in zip(names, sizes.tolist()):
            collector.num_positions[name] += size

        for kind, x, covariances in (
            ("A", a, collector.A_cov_dict),
            ("S", g, collector.S_cov_dict),
        ):
            x = zero_unsummed(x, sizes)
            here = [
                i
                for i, name in enumerate(names)
                if collector.owners is None or (name, kind) in collector.local
            ]
            if here:
                rows = x if len(here) == len(names) else x[here]
                add_grams([covariances[names[i]] for i in here], rows)
            away = sorted(set(range(len(names))) - set(here))
            if not away:
                continue

            def add(owned: list[str], rows: Tensor, _, covariances=covariances):
                add_grams([covariances[name] for name in owned], rows)

            exchange_rows(
                collector, [names[i] for i in away], x[away], counts[:, away], add
            )


class ExpertCorrections(CollectorExpertSums["LambdaCollector"]):
    """Adds the experts' eigenvalue corrections to a :class:`LambdaCollector`'s."""

    def begin(
        self, documents: Tensor, tokens: Tensor, experts: Tensor, summed: Tensor | None
    ) -> RoutedCounts:
        num_documents = getattr(self.layer.router, NUM_EXAMPLES_ATTR)
        if self.collector.owners is not None:
            shapes = self.collector._batch_shapes or gather_batch_shapes(
                num_documents, device=documents.device
            )
            num_documents = max(shape[0] for shape in shapes)
        shape = (len(self.layer.names["up"]), num_documents)
        return RoutedCounts(documents, experts, summed, shape)

    def add_rows(
        self, names: list[str], a: Tensor, g: Tensor, counts: Tensor, rank: int
    ) -> None:
        collector = self.collector
        here = [
            i
            for i, name in enumerate(names)
            if collector.owners is None or name in collector.local
        ]
        if len(here) == len(names):
            self.correct(names, a, g, counts[rank])
            return
        if here:
            self.correct([names[i] for i in here], a[here], g[here], counts[rank, here])
        away = sorted(set(range(len(names))) - set(here))
        in_dim = a.shape[2]

        def add(owned: list[str], rows: Tensor, documents: Tensor):
            self.correct(owned, rows[..., :in_dim], rows[..., in_dim:], documents)

        exchange_rows(
            collector,
            [names[i] for i in away],
            torch.cat([a[away], g[away]], dim=-1),
            counts[:, away],
            add,
        )

    def correct(self, names: list[str], a: Tensor, g: Tensor, counts: Tensor) -> None:
        """Add the squared, rotated gradient of every document to the corrections
        of ``names``, from their rows ``a`` [names, width, I] and ``g`` [names,
        width, O], ordered by document as counted in ``counts`` [names, documents].
        """
        if not counts.any():
            return
        collector, device = self.collector, a.device

        rows = counts.sum(1).tolist()
        a_first, g_first = rows_first(counts, g.shape[2], a.shape[2])

        def rotate(
            x: Tensor, eigenvectors: dict[str, Tensor], first: list[bool]
        ) -> Tensor:
            """The rows of every name after each other, without the padding."""
            x = x.to(collector.dtype)
            return torch.cat(
                [
                    x_i[:size] @ eigenvectors[name] if rotated else x_i[:size]
                    for name, x_i, size, rotated in zip(names, x, rows, first)
                ]
            )

        a = rotate(a, collector.eigen_a, a_first)
        g = rotate(g, collector.eigen_g, g_first)
        sizes = counts.flatten()
        starts = sizes.cumsum(0) - sizes
        num_documents = counts.shape[1]

        # One process keeps some modules' corrections on the CPU, and adds to them
        # on the device, which is faster.
        saved = [collector.eigenvalue_corrections[name] for name in names]
        totals = [total.to(device) for total in saved]
        for documents, gradients in document_gradients(a, g, starts, sizes):
            # A call may write to each total once, so a module's documents go in
            # different calls.
            calls: list[dict[int, Tensor]] = []
            seen: Counter[int] = Counter()
            for document, gradient in zip(documents, gradients.unbind()):
                module = document // num_documents
                if not g_first[module]:
                    gradient = collector.eigen_g[names[module]].mT @ gradient
                if not a_first[module]:
                    gradient = gradient @ collector.eigen_a[names[module]]
                if seen[module] == len(calls):
                    calls.append({})
                calls[seen[module]][module] = gradient
                seen[module] += 1
            for call in calls:
                grads = list(call.values())
                torch._foreach_addcmul_([totals[m] for m in call], grads, grads)

        for total, target in zip(totals, saved):
            if total is not target:
                target.copy_(total)


class ExpertGradients(CollectorExpertSums["GradientCollector"]):
    """Gives a :class:`GradientCollector` the experts' gradients for every document,
    or for every span with ``attribute_spans``."""

    def collected(self) -> Tensor | None:
        spans = self.collector.current_position_spans()
        return None if spans is None else spans.flatten() >= 0

    def begin(
        self, documents: Tensor, tokens: Tensor, experts: Tensor, summed: Tensor | None
    ) -> RoutedCounts:
        num_documents = getattr(self.layer.router, NUM_EXAMPLES_ATTR)
        spans = self.collector.current_position_spans()
        if spans is not None:
            assert self.collector._current_spans is not None
            documents = spans.to(tokens.device).flatten()[tokens]
            num_documents = len(self.collector._current_spans[0])
        shape = (len(self.layer.names["up"]), num_documents)
        # Ranks collect their own gradients, from different numbers of batches.
        return RoutedCounts(documents, experts, summed, shape, gather=False)

    def add_rows(
        self, names: list[str], a: Tensor, g: Tensor, counts: Tensor, rank: int
    ) -> None:
        collector, counts = self.collector, counts[rank]
        if collector.per_module_projection_dim is not None:
            a, g = self.project(names, a, "right"), self.project(names, g, "left")

        dtype, preconditioner = g.dtype, collector.projection_preconditioner
        if preconditioner is not None and not preconditioner.eigen_a.keys() >= {*names}:
            preconditioner = None  # Left to the collector
        a_first, g_first = [], []
        if preconditioner is not None:
            a_first, g_first = rows_first(counts, g.shape[2], a.shape[2])
            sizes = counts.sum(1).tolist()
            a = self.rotate(names, a, sizes, preconditioner.eigen_a, a_first)
            g = self.rotate(names, g, sizes, preconditioner.eigen_g, g_first)

        # Rows are ordered by document within each name.
        width, num_documents = a.shape[1], counts.shape[1]
        starts = counts.cumsum(1) - counts + torch.arange(len(names))[:, None] * width
        a, g = a.flatten(0, 1), g.flatten(0, 1)
        shape = (num_documents, g.shape[1], a.shape[1])
        step = max(1, MAX_ELEMENTS // math.prod(shape))
        for i in range(0, len(names), step):
            part = slice(i, i + step)
            grads = a.new_zeros(len(names[part]) * num_documents, *shape[1:])
            for documents, gradients in document_gradients(
                a, g, starts[part].flatten(), counts[part].flatten()
            ):
                grads[torch.tensor(documents, device=grads.device)] = gradients
            grads = grads.view(-1, *shape)
            if preconditioner is None:
                collector.collect_experts(names[part], grads)
                continue
            for j, grad in enumerate(grads, start=i):
                grad = preconditioner.finish_rotation(
                    names[j], grad, g_first[j], a_first[j]
                )
                collector.add_global_projection(names[j], grad.to(dtype))

    def rotate(
        self,
        names: list[str],
        x: Tensor,
        sizes: list[int],
        eigenvectors: dict[str, Tensor],
        first: list[bool],
    ) -> Tensor:
        """The rows [names, width, D] in float32, times the eigenvectors of the names
        marked in ``first``."""
        x = x.to(torch.float32, copy=True)
        for i, (name, size, rotated) in enumerate(zip(names, sizes, first)):
            if rotated:
                x[i, :size] = x[i, :size] @ eigenvectors[name]
        return x

    def project(
        self, names: list[str], x: Tensor, role: Literal["left", "right"]
    ) -> Tensor:
        """The rows [names, width, D] times each name's projection matrix."""
        p = self.collector.per_module_projection_dim
        assert p is not None
        matrices = [
            self.collector.projection(name, p, x.shape[2], role, x.device, x.dtype)
            for name in names
        ]
        return torch.bmm(x, torch.stack(matrices).mT)


def attach_expert_sums(collector: C, sums: type[CollectorExpertSums[C]]) -> set[str]:
    """Have the experts of the collector's MoE layers run in batches. Returns the
    target modules whose rows are summed there, which need no hooks."""
    attached = set()
    for layer in collector.expert_layers:
        setattr(layer.router, EXPERT_SUMS_ATTR, sums(layer, collector))
        attached.update(*layer.names.values())
    return attached & collector.target_info.keys()
