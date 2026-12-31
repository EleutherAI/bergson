from collections.abc import Callable

import torch
from torch import Tensor

from bergson.gradients import OuterProductGradients
from bergson.score.score_writer import ScoreWriter

STACKED_QUERIES_NUMEL = 1 << 24
"""Most query gradient entries to stack for scoring several modules at once."""

MAX_DIRECT_LOW_RANK_BATCH_SIZE = 1
"""Maximum dense gradient rows per worker to score directly against query factors."""


def low_rank_query(
    grads: Tensor, shape: tuple[int, int], rank: int, full_svd: bool = False
) -> tuple[Tensor, Tensor]:
    """Rank-``rank`` factors of a module's query gradients, as Kronfluence's
    ``query_gradient_low_rank``.

    ``grads`` is ``[Q, out * in]``; returns ``left`` ``[Q, out, rank]`` and
    ``right`` ``[Q, rank, in]`` with ``left @ right`` the truncated SVD of each
    ``[out, in]`` gradient, singular values folded into ``left``. The SVD runs
    in fp32, whatever the gradients' dtype.
    """
    mats = grads.reshape(len(grads), *shape).float()
    if full_svd:
        U, S, Vh = torch.linalg.svd(mats, full_matrices=False)
        U, S, Vh = U[..., :rank], S[..., :rank], Vh[..., :rank, :]
    else:
        U, S, V = torch.svd_lowrank(mats, q=rank)
        Vh = V.mT
    # Keep each singular vector contiguous so scoring can flatten Q and rank
    # together without copying the factors for every document.
    left = (U.mT * S.unsqueeze(-1)).contiguous().mT
    return left, Vh.contiguous()


class Scorer:
    """
    Scores training gradients against query gradients.

    Accepts an optional ``index_transform`` callable that is applied to each
    batch of index gradients before scoring. This can be used for
    preconditioning, projection, or any other per-batch transformation.
    When no transform is needed, pass ``None`` (identity is used).

    Accepts a ScoreWriter for saving the scores (disk or in-memory).
    """

    def __init__(
        self,
        query_grads: dict[str, Tensor],
        modules: list[str],
        writer: ScoreWriter,
        device: torch.device,
        dtype: torch.dtype,
        *,
        unit_normalize: bool = False,
        score_mode: str = "individual",
        attribute_tokens: bool = False,
        index_transform: Callable[[dict[str, Tensor]], dict[str, Tensor]] | None = None,
        query_offset: int = 0,
        query_low_rank: dict[str, tuple[Tensor, Tensor]] | None = None,
    ):
        """
        Initialize the scorer.

        Parameters
        ----------
        query_grads : dict[str, Tensor]
            Query gradients keyed by module name. Should already be
            preconditioned if preconditioning is desired.
        modules : list[str]
            List of module names to use for scoring.
        writer : ScoreWriter
            Writer for score output (InMemoryScoreWriter or MemmapScoreWriter).
        device : torch.device
            Device to perform scoring on.
        dtype : torch.dtype
            Dtype for scoring computation.
        unit_normalize : bool
            Whether to unit normalize gradients before scoring.
        score_mode : str
            Scoring mode: "individual" or "nearest".
        attribute_tokens : bool
            Whether gradients are per-token (rows = total_valid tokens).
        index_transform : Callable | None
            Optional transform applied to index gradients per-batch before
            scoring. Receives and returns ``dict[str, Tensor]``. When ``None``,
            index gradients are used as-is.
        query_offset : int
            Position of this scorer's first query in the full query set.
        query_low_rank : dict[str, tuple[Tensor, Tensor]] | None
            Rank-``r`` factors ``(left [Q, out, r], right [Q, r, in])`` from
            ``low_rank_query``, used in place of ``query_grads`` for the modules
            they name.
        """
        self.device = device
        self.dtype = dtype
        self.modules = modules
        self.unit_normalize = unit_normalize
        self.score_mode = score_mode
        self.attribute_tokens = attribute_tokens
        self.writer = writer
        self.index_transform = index_transform
        self.query_offset = query_offset

        # Only an index transform needs a batch's modules together.
        self.streaming = index_transform is None
        self._scores: Tensor | None = None
        self._sq_norm: Tensor | None = None

        self.query_low_rank = {
            m: (left.to(self.device, self.dtype), right.to(self.device, self.dtype))
            for m, (left, right) in (query_low_rank or {}).items()
        }
        # Pre-transposed for scoring: per-module [dim_m, n_queries]
        self.query_grads_t = {
            m: query_grads[m].to(device=self.device, dtype=self.dtype).T
            for m in modules
            if m not in self.query_low_rank
        }

    def __call__(
        self,
        indices: list[int],
        mod_grads: dict[str, Tensor | OuterProductGradients],
    ):
        """Score a batch of training gradients, or finish one fed by ``accumulate``."""
        if self._scores is not None:
            scores, sq_norm = self._scores, self._sq_norm
            self._scores = self._sq_norm = None
            scores = self._reduce(scores, sq_norm)
        else:
            scores = self.score(mod_grads)
        self.writer(indices, scores, query_offset=self.query_offset)

    def write_scores(self, indices: list[int], scores: Tensor) -> None:
        """Write a batch's precomputed ``[rows, num_queries]`` dot products."""
        self.writer(indices, self._reduce(scores, None), query_offset=self.query_offset)

    @torch.inference_mode()
    def accumulate(self, name: str, g: Tensor | OuterProductGradients) -> None:
        """Add one module's gradients to the current batch; ``__call__`` finishes it."""
        assert self.streaming, "accumulate needs a scorer without index_transform"
        if name not in self.query_grads_t and name not in self.query_low_rank:
            return
        self._scores, self._sq_norm = self._add_module(
            name, g, self._scores, self._sq_norm
        )

    @property
    def accumulating(self) -> bool:
        """Whether any module has been added to the current batch."""
        return self._scores is not None

    @torch.inference_mode()
    def accumulate_modules(self, names: list[str], grads: Tensor) -> None:
        """:meth:`accumulate` for several modules' gradients [names, rows, dim]."""
        assert self.streaming, "accumulate needs a scorer without index_transform"
        for i, name in enumerate(names):
            if name in self.query_low_rank:
                self.accumulate(name, grads[i])

        scored = [i for i, name in enumerate(names) if name in self.query_grads_t]
        if not scored:
            return

        # One product per module is faster than a few large ones in a batch
        step = STACKED_QUERIES_NUMEL // self.query_grads_t[names[scored[0]]].numel()
        if step < 16:
            for i in scored:
                self.accumulate(names[i], grads[i])
            return

        for start in range(0, len(scored), step):
            part = scored[start : start + step]
            g = grads[part].to(self.device, self.dtype, non_blocking=True)
            queries = torch.stack([self.query_grads_t[names[i]] for i in part])
            scores = torch.bmm(g, queries).float().sum(0)
            self._scores = scores if self._scores is None else self._scores.add_(scores)
            if self.unit_normalize:
                n = g.float().pow(2).sum(dim=(0, 2))
                self._sq_norm = n if self._sq_norm is None else self._sq_norm.add_(n)

    def _add_module(
        self,
        name: str,
        g: Tensor | OuterProductGradients,
        scores: Tensor | None,
        sq_norm: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        """Add module ``name``'s GEMM against the queries to the running sums,
        accumulating in fp32 so a bf16 scoring dtype keeps small contributions."""
        g = g.to(self.device, self.dtype, non_blocking=True)
        low_rank = self.query_low_rank.get(name)
        if isinstance(g, OuterProductGradients) and g.per_example:
            if low_rank is None or self.unit_normalize:
                g = _materialized(g)

        if low_rank is not None:
            part = _low_rank_dot(g, *low_rank).float()
        elif isinstance(g, OuterProductGradients):
            part = g.dot(self.query_grads_t[name].T).float()
        else:
            part = (g @ self.query_grads_t[name]).float()
        scores = part if scores is None else scores.add_(part)

        if self.unit_normalize:
            if isinstance(g, OuterProductGradients):
                n = g.sq_norm()
            else:
                n = g.float().pow(2).sum(dim=1)
            sq_norm = n if sq_norm is None else sq_norm.add_(n)
        return scores, sq_norm

    @torch.inference_mode()
    def score(self, index_grads: dict[str, Tensor | OuterProductGradients]) -> Tensor:
        """Compute scores for a batch of gradients."""
        if self.index_transform is not None:
            index_grads = self.index_transform(
                {m: _materialized(grads) for m, grads in index_grads.items()}
            )  # type: ignore[assignment]

        # scores[b, q] = sum_m g_b[m] . q_q[m]; per-module GEMMs avoid
        # materializing a [batch, total_dim] concat of the index gradients
        scores = None
        sq_norm = None
        for m in self.modules:
            scores, sq_norm = self._add_module(m, index_grads[m], scores, sq_norm)

        return self._reduce(scores, sq_norm)

    def _reduce(self, scores: Tensor | None, sq_norm: Tensor | None) -> Tensor:
        """Normalize the summed scores and apply the score mode."""
        assert scores is not None, "Scorer requires at least one module"
        if self.unit_normalize:
            assert sq_norm is not None
            scores = scores / sq_norm.sqrt().clamp_min_(1e-12).unsqueeze(1)

        if self.score_mode == "nearest":
            # Keep the query dimension: ScoreWriter expects [rows, width].
            return scores.max(dim=-1, keepdim=True).values

        return scores


def _low_rank_dot(
    g: Tensor | OuterProductGradients, left: Tensor, right: Tensor
) -> Tensor:
    """Dot products ``[rows, Q]`` of gradients with rank-``r`` queries
    ``left [Q, out, r] @ right [Q, r, in]``.

    Outer-product gradients ``g ⊗ a`` (without an Adam divisor) are contracted
    with the factors directly, ``sum_k (g . left_k)(right_k . a)`` per token,
    which never forms an ``[out, in]`` matrix. Small batches of dense gradients
    can also be scored directly. Larger batches reuse the rebuilt queries.
    """
    if isinstance(g, OuterProductGradients) and g.divisor is None:
        # Contract a few rows at a time so the [rows, Q, r] products stay small.
        positions = g.g.shape[1] if g.per_example else 1
        n = max(1, 2**28 // (positions * left.shape[0] * left.shape[2]))
        parts = []
        for i in range(0, len(g.g), n):
            gl = torch.einsum("...o,qor->...qr", g.g[i : i + n], left)
            ar = torch.einsum("...w,qrw->...qr", g.a[i : i + n], right)
            part = (gl.float() * ar).sum(-1)
            parts.append(part.sum(1) if g.per_example else part)
        out = torch.cat(parts)
        if g.bias is not None:
            assert g.bias_col is not None
            col = torch.einsum("w,qrw->qr", g.bias_col.to(right.dtype), right)
            out = out + (torch.einsum("no,qor->nqr", g.bias, left) * col).sum(-1)
        return out
    if isinstance(g, Tensor) and 0 < len(g) <= MAX_DIRECT_LOW_RANK_BATCH_SIZE:
        # Contract the wider dimension first in <G, LR> = <L.T @ G, R>.
        # The intermediate has Q * rank * min(out, in) entries per document.
        grad = g.reshape(len(g), left.shape[1], right.shape[2])
        if grad.shape[1] < grad.shape[2]:
            grad, left, right = grad.mT, right.mT, left.mT
        vectors = left.mT.flatten(0, 1)
        if len(g) == 1:
            grad = grad[0]
            multiply = torch.mm
        else:
            vectors = vectors.expand(len(g), -1, -1)
            multiply = torch.bmm
        if grad.is_cuda and grad.dtype in (torch.float16, torch.bfloat16):
            projected = multiply(vectors, grad, out_dtype=torch.float32)
        else:
            projected = multiply(vectors, grad)
        return projected.view(len(g), *right.shape).mul_(right).sum((2, 3))

    full = torch.bmm(left, right).flatten(1)
    if isinstance(g, OuterProductGradients):
        return g.dot(full)
    return g @ full.T


def _materialized(grads: Tensor | OuterProductGradients) -> Tensor:
    if isinstance(grads, OuterProductGradients):
        return grads.materialize().flatten(1)
    return grads
