from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from datasets import Dataset, concatenate_datasets
from torch import Tensor

from ..data import pad_and_tensor


def mask_padded_rows(batch: dict) -> tuple[dict, int]:
    """Remove ``example_weight`` and mask out the rows it zeroes, so all ranks
    keep the same batch size. Returns the batch and its supervised token count.
    """
    weight = batch.pop("example_weight", None)
    if weight is not None:
        live = (weight != 0).reshape(len(weight), -1).any(dim=1)
        batch["labels"] = batch["labels"].masked_fill(~live[:, None], -100)
        if "shift_loss_mask" in batch:
            batch["shift_loss_mask"] = batch["shift_loss_mask"] & live[:, None]
    return batch, int((batch["labels"][:, 1:] != -100).sum())


@dataclass(frozen=True)
class Padding:
    """How much of the padded dataset is padding, and how to keep padding from
    affecting influence scores.

    A run weights either documents, as a vector with one entry per document,
    or tokens, as a grid with one row per example. ``num_docs`` counts the
    vector entries that are pure padding and ``num_examples`` the grid rows.
    Each is one if the pad rows share a synthetic id, ``doc_ids`` for the
    first and ``example_ids`` for the second, and ``num_rows`` if they do not;
    the two are decided separately. Pass the weights to :meth:`zero_weights`
    and the scores to :meth:`trim`, which use whichever count matches.
    """

    num_rows: int = 0
    num_docs: int = 0
    num_examples: int = 0

    def __bool__(self) -> bool:
        return bool(self.num_rows)

    def _trailing_pad_len(self, t: Tensor) -> int:
        return self.num_docs if t.ndim == 1 else self.num_examples

    def zero_weights(self, weights: Tensor) -> None:
        """Zero the pad rows' weights in place."""
        if n := self._trailing_pad_len(weights):
            weights.data[-n:] = 0.0

    def trim(self, scores: Tensor) -> Tensor:
        """Return ``scores`` without the entries the pad rows produced."""
        n = self._trailing_pad_len(scores)
        return scores[:-n] if n else scores


def pad_dataset_to_batch_size(
    dataset: Dataset,
    batch_size: int,
    num_docs: int,
    label: str,
    global_rank: int,
) -> tuple[Dataset, int, Padding]:
    """Pad dataset to be divisible by batch_size by repeating the last example.

    Repeating a row copies its ``doc_ids``, which would add the pad rows'
    scores to the last document; they are given a separate document id
    instead, so one zeroed weight entry covers all of them. An ``example_ids``
    column, which per-token weights index by, is re-pointed the same way.
    """
    remainder = len(dataset) % batch_size
    if not remainder:
        return dataset, num_docs, Padding()

    pad_count = batch_size - remainder
    total = len(dataset)
    last = dataset[total - 1]

    if "example_ids" in dataset.column_names:
        last = {**last, "example_ids": max(dataset["example_ids"]) + 1}
        num_examples = 1
    else:
        num_examples = pad_count

    if "doc_ids" in dataset.column_names:
        last = {**last, "doc_ids": [num_docs] * len(last["doc_ids"])}
        num_docs += 1
        padding = Padding(pad_count, num_docs=1, num_examples=num_examples)
    else:
        num_docs = total + pad_count
        padding = Padding(pad_count, num_docs=pad_count, num_examples=num_examples)

    # Built in memory: the pad rows are a handful of copies of the last row.
    pad_rows = Dataset.from_dict(
        {k: [v] * pad_count for k, v in last.items()}, features=dataset.features
    )
    dataset = concatenate_datasets([dataset, pad_rows])
    if global_rank == 0:
        print(
            f"{label}: padded {pad_count}/{total + pad_count} examples "
            f"(weight=0) to fill last batch"
        )
    return dataset, num_docs, padding


class DataStream:
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        *,
        device: torch.device | str = "cpu",
        input_key: str = "text",
        weight_shape: tuple[int, ...] | None = None,
    ):
        self.batch_size = batch_size
        self.dataset = dataset
        self.device = torch.device(device)
        self.input_key = input_key
        self.n = len(dataset)
        self.num_batches = self.n // batch_size

        # If a shape isn't provided, assume that each sequence contains one document
        if weight_shape is None:
            weight_shape = (self.n,)

        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.weights = torch.nn.Parameter(torch.ones(*weight_shape, device=device))

    @property
    def requires_grad(self) -> bool:
        return self.weights.requires_grad

    @requires_grad.setter
    def requires_grad(self, value: bool):
        self.weights.requires_grad = value

    def batch_rows(self, i: int) -> list[int]:
        """The current rank's dataset row indices for batch ``i``."""
        rng = range(
            i * self.batch_size,
            min((i + 1) * self.batch_size, len(self.dataset)),
        )
        return list(rng)[self.rank :: self.world_size]

    def all_batch_rows(self, i: int) -> list[int]:
        """Every rank's dataset row indices for batch ``i``."""
        return list(range(i * self.batch_size, min((i + 1) * self.batch_size, self.n)))

    def __getitem__(self, i: int) -> dict:
        if i < 0 or i >= len(self):
            raise IndexError("DataStream index out of range")
        return self.collate(self.batch_rows(i))

    def full_batch(self, i: int) -> dict:
        """Batch ``i`` with every rank's rows. Doesn't communicate with other
        ranks."""
        if i < 0 or i >= len(self):
            raise IndexError("DataStream index out of range")
        return self.collate(self.all_batch_rows(i), sync_max_len=False)

    def collate(self, indices: list[int], sync_max_len: bool = True) -> dict:
        """Model inputs and example weights for dataset rows ``indices``. When
        ``sync_max_len`` is True, pads to the longest sequence across ranks."""
        batch = self.dataset[indices]
        x, y, shift_loss_mask, _ = pad_and_tensor(
            batch["input_ids"],
            labels=batch.get("labels"),
            device=self.device,
            sync_max_len=sync_max_len,
        )
        # If the weights are 1D, we assume they correspond to documents and look for
        # "doc_ids" in the batch to index them. If they're 2D, they correspond to tokens
        index: Any = indices
        if self.weights.ndim == 2:
            # One weight row per example: a shuffled multi-epoch stream reaches
            # its rows through "example_ids". Truncate to the max sequence
            # length in the batch to avoid indexing errors.
            rows = (
                torch.tensor(batch["example_ids"], device=self.device)
                if "example_ids" in batch
                else indices
            )
            index = (rows, slice(None, x.shape[1]))
        elif "doc_ids" in batch:
            index = torch.tensor(batch["doc_ids"], device=self.device)
            # doc_ids may be longer than the per-batch padded seq_len (unpacked
            # path stores doc_ids at dataset-wide max_len); truncate to match.
            if index.ndim == 2:
                index = index[:, : x.shape[1]]

        return {
            "input_ids": x,
            "labels": y,
            "example_weight": self.weights[index],
            "shift_loss_mask": shift_loss_mask,
        }

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __len__(self):
        return self.num_batches

    def __reversed__(self):
        for i in reversed(range(len(self))):
            yield self[i]


def attach_doc_ids_if_missing(dataset: Dataset) -> Dataset:
    """Ensure the dataset has a ``doc_ids`` column.

    ``doc_ids`` is a per-row list of length ``max_seq_len`` giving the
    document id of every token position in that row. Chunked/packed
    datasets already have it (multiple docs may share a chunk). For
    one-doc-per-row datasets the column is synthesized as
    ``[row_index] * max_seq_len`` so the two cases look identical to
    downstream code (DataStream indexing, per-doc aggregation via
    ``scatter_add(doc_ids, scores)``).

    No-op if ``doc_ids`` is already present.
    """
    if "doc_ids" in dataset.column_names:
        return dataset
    if "length" in dataset.column_names:
        seq_len = max(dataset["length"])
    else:
        seq_len = max(len(row) for row in dataset["input_ids"])
    return dataset.map(
        lambda _, idx: {"doc_ids": [idx] * seq_len},
        with_indices=True,
        desc="Attaching doc_ids",
    )


def attach_example_ids(dataset: Dataset) -> Dataset:
    """Number the rows so per-token weights and scores keep one row per
    example across the shuffled epochs. No-op if ``example_ids`` is present."""
    if "example_ids" in dataset.column_names:
        return dataset
    return dataset.add_column("example_ids", list(range(len(dataset))))


def shuffled_epochs(
    dataset: Dataset, seed: int, num_epochs: int, epoch_doc_offset: int = 0
) -> Dataset:
    """Concatenate `num_epochs` independently shuffled copies of `dataset`.

    Each epoch is seeded off `seed`, so the full sequence is reproducible:
    MAGIC's backward pass replays these exact steps. A nonzero
    `epoch_doc_offset` adds `epoch * epoch_doc_offset` to epoch `epoch`'s
    doc_ids, so each epoch's pass over a document gets its own weight.
    """
    assert num_epochs >= 1, f"num_epochs must be >= 1, got {num_epochs}"
    epochs = []
    for epoch in range(num_epochs):
        shuffled = dataset.shuffle(seed=seed + epoch)
        if epoch_doc_offset and epoch:
            shuffled = shuffled.map(
                lambda batch, offset: {
                    "doc_ids": [[d + offset for d in row] for row in batch["doc_ids"]]
                },
                batched=True,
                fn_kwargs={"offset": epoch * epoch_doc_offset},
                desc=f"Numbering epoch {epoch} doc_ids",
            )
        epochs.append(shuffled)
    return concatenate_datasets(epochs)
