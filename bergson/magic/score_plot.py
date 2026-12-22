"""Plot the magnitude of MAGIC attribution scores against training step."""

import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from datasets import Dataset


def score_rows_by_step(
    dataset: Dataset, batch_size: int, num_score_rows: int, id_column: str
) -> list[np.ndarray]:
    """Return, for each optimizer step, the score rows that step trained on.

    ``dataset`` is the training stream in the order the run consumed it
    (shuffled epochs, then any padding), ``batch_size`` rows a step. A score
    row is named by ``id_column``: ``doc_ids`` for per-document scores, which
    are stored in document order rather than training order, and
    ``example_ids`` for per-token ones. Ids at or past ``num_score_rows`` are
    padding and are dropped. A trailing partial step is dropped.
    """
    ids = dataset.select_columns([id_column])
    out = []
    for step in range(len(dataset) // batch_size):
        rows = ids[step * batch_size : (step + 1) * batch_size][id_column]
        flat = np.unique(np.concatenate([np.ravel(r) for r in rows]).astype(np.int64))
        out.append(flat[flat < num_score_rows])
    return out


def first_step_of_rows(step_rows: list[np.ndarray], num_score_rows: int) -> np.ndarray:
    """The first step at which each score row was trained on, or -1 if never."""
    first = np.full(num_score_rows, -1, dtype=np.int64)
    for step, rows in enumerate(step_rows):
        rows = rows[first[rows] < 0]
        first[rows] = step
    return first


def per_step_level(scores: np.ndarray, step_rows: list[np.ndarray]) -> np.ndarray:
    """Return the median ``log10|score|`` of the rows each step trained on.

    ``step_rows[s]`` are the score rows of step ``s`` (see
    :func:`score_rows_by_step`). Trailing axes (token position, query) are
    pooled into the step, and a step with no finite nonzero score comes back
    NaN.
    """
    a = np.abs(np.asarray(scores, dtype=np.float64))
    level = np.full(len(step_rows), np.nan)
    for step, rows in enumerate(step_rows):
        x = a[rows].ravel()
        x = x[np.isfinite(x) & (x > 0)]
        if x.size:
            level[step] = np.median(np.log10(x))
    return level


def plot_score_trajectory(
    scores: np.ndarray,
    dataset: Dataset,
    batch_size: int,
    out: Path,
    *,
    id_column: str = "doc_ids",
    num_epochs: int = 1,
    lrs: Sequence[float] | None = None,
) -> Path | None:
    """Write the per-step score level to ``out``, or return None if it can't be.

    ``dataset`` is the training stream the run consumed, so each step is
    matched to the score rows it trained on. Each score row must belong to one
    step: per-epoch scores, or any scores of a one-epoch run. ``lrs``, the
    learning rate of each step, is drawn in a panel below.

    The scores are already saved by the time this runs, so a missing matplotlib
    or a failed plot must not take the run down with it.
    """
    try:
        from matplotlib.figure import Figure

        step_rows = score_rows_by_step(dataset, batch_size, len(scores), id_column)
        level = per_step_level(scores, step_rows)
        if not np.isfinite(level).any():
            return None

        fig = Figure(figsize=(9, 5.5 if lrs is not None else 4))
        if lrs is not None:
            ax, lr_ax = fig.subplots(
                2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]}
            )
        else:
            ax, lr_ax = fig.subplots(), None
        ax.scatter(np.arange(len(level)), level, s=4)
        ax.set_ylabel("median log10|score|")

        # Epochs are concatenated before padding, so each spans len/epochs rows.
        steps_per_epoch = len(dataset) / max(num_epochs, 1) / batch_size
        for a in (ax, lr_ax):
            if a is None:
                continue
            for epoch in range(1, num_epochs):
                a.axvline(epoch * steps_per_epoch, color="0.6", lw=0.8, ls="--")
            a.grid(alpha=0.15)
        if lr_ax is not None:
            lr_ax.plot(np.arange(len(lrs)), lrs, lw=1.5)
            lr_ax.set_ylabel("learning rate")
        (lr_ax or ax).set_xlabel("training step")
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        return out
    except ImportError:
        return None
    except Exception as e:
        warnings.warn(f"Score plot failed ({type(e).__name__}: {e}); scores are saved.")
        return None
