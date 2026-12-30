from dataclasses import dataclass

from ..config.config import ValidationConfig


@dataclass
class MagicConfig(ValidationConfig):
    """Special config for MAGIC attribution."""

    backward_save_every: int = 0
    """How often (in steps) to save backward state for resume."""

    cleanup_ckpts: bool = True
    """Whether to delete all but the last checkpoint during the backward pass."""

    double_backward_batch_size: int | None = None
    """Max sequences per double-backward graph in the micro-batched backward
    (requires ``grad_accum_steps > 1``). The graph retains several vocab-sized
    tensors per sequence, so it dominates the backward's peak memory. Exact
    under any split; ignored under dropout (``train_mode``), where the replay
    must reuse the forward's micro-batches."""

    queries_per_backward: int = 1
    """With ``query.aggregation`` ``none``, how many queries share one backward
    pass: each replayed training step and each traced step's forward runs once
    for all of them, so an extra query costs only its own VJPs. Each query
    holds its own parameter- and optimizer-state-sized cotangents on the
    device."""

    attribute_tokens: bool = False
    """Whether to compute attribution scores per token (instead of per sequence);
    the same toggle as ``IndexConfig.attribute_tokens``."""

    per_epoch_scores: bool = False
    """Whether to give each epoch's pass over a document its own score, written
    to ``epoch_scores/`` with row ``epoch * num_train_docs + doc_id`` and the
    step it was trained at; ``scores/`` still holds their sum per document."""

    skip_validation: bool = True
    """Set to False to run a leave-k-out retraining validation loop in the
    same job."""

    use_modula: bool = False
    """Normalize weight updates in the modular norm (modula package).
    Improves metasmoothness of the training trajectory for better attribution."""

    # TODO(Lucia Quirke, December 2026): remove per_token backward compatibility.
    per_token: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.data.span_column:
            raise ValueError(
                "MAGIC does not support data.span_column; attribute_tokens and sum "
                "each span's rows, which gives the same scores."
            )
        if self.per_token:
            self.attribute_tokens = True
        if self.per_epoch_scores and self.attribute_tokens:
            raise ValueError("per_epoch_scores scores documents, not tokens.")
        if self.per_epoch_scores and not self.skip_validation:
            raise ValueError(
                "per_epoch_scores weights each epoch's pass separately, so the "
                "leave-k-out retrains would remove a document from one epoch only. "
                "Validate the summed scores/ in a separate run."
            )
        if self.queries_per_backward < 1:
            raise ValueError("queries_per_backward must be at least 1.")
        if self.query.aggregation == "none" and self.query.contrast is not None:
            raise ValueError(
                "query.contrast subtracts one aggregated query from another; "
                "use query.aggregation 'mean' or 'sum', not 'none'."
            )
        # Per-query MAGIC needs one document per row.
        if self.query.aggregation == "none" and self.query.chunk_length > 0:
            raise ValueError(
                "query.chunk_length must be 0 for per-query MAGIC "
                "(query.aggregation='none'); use query.truncation for "
                "long documents."
            )
