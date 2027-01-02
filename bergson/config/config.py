import math
import os
from abc import ABC
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal, Union

import torch
from simple_parsing import Serializable, field

from ..hessians.inversion import Inversion
from .validation import (
    FilterConfig,
    LDSConfig,
    WeightStepConfig,
    migrate_query_config,
    migrate_validation_config,
    tagged_subgroups,
)

SaveMode = Literal["all", "sqrt", "log", "interval", "final"]


def default_nproc_per_node() -> int:
    """One process per visible GPU, or a single process on a CPU-only
    machine — a zero world size would divide by zero downstream."""
    return max(1, torch.cuda.device_count())


@dataclass
class DataConfig(Serializable):
    dataset: str = "NeelNanda/pile-10k"
    """Dataset identifier to build the index from."""

    split: str = "train"
    """Split of the dataset to use for building the index."""

    subset: str | None = None
    """Subset of the dataset to use for building the index."""

    prompt_column: str = "text"
    """Column in the dataset that contains the prompts."""

    completion_column: str = ""
    """Optional column in the dataset that contains the completions."""

    conversation_column: str = ""
    """Optional column in the dataset that contains the conversation."""

    reward_column: str = ""
    """Optional column in the dataset that contains the rewards.
    When specified, gradients are calculated using the policy
    gradient loss from Dr. GRPO. https://arxiv.org/abs/2503.20783"""

    advantage_column: str = ""
    """Optional column in the dataset that contains per-example advantages, e.g.
    those logged by a GRPO trainer. When specified, gradients are calculated using
    the Dr. GRPO policy gradient loss."""

    skip_nan_rewards: bool = False
    """Whether to skip examples with NaN rewards or advantages."""

    truncation: bool = False
    """Whether to truncate long documents to fit the token budget."""

    format_template: str = ""
    """Path to a YAML containing a Jinja2 template specifying how to
    format dataset rows into text. The YAML must contain `doc_to_text`
    and optionally `doc_to_target` and `doc_to_choice`. MCQA YAML
    available at `bergson/templates/mcqa.yaml`."""

    data_kwargs: str = ""
    """Arguments to pass to the dataset constructor in the format
    arg1=val1,arg2=val2."""

    chunk_length: int = 0
    """When positive, concatenate and chunk the documents into fixed-length token
    sequences of this length. Incompatible with truncation and format_template."""

    span_column: str | None = None
    """Optional column containing a list of span start positions for each document
    in a pre-tokenized dataset. When present continuous spans of tokens are attributed
    instead of documents. Start positions must be increasing and begin
    at 0. Incompatible with ``chunk_length``."""

    def __post_init__(self):
        if self.reward_column and self.advantage_column:
            raise ValueError(
                "reward_column and advantage_column cannot both be specified"
            )
        if self.chunk_length > 0:
            if self.truncation:
                raise ValueError("chunk_length and truncation cannot both be True")
            if self.format_template:
                raise ValueError(
                    "chunk_length and format_template cannot both be specified"
                )
            if self.span_column:
                raise ValueError(
                    "chunk_length and span_column cannot both be specified"
                )


@dataclass
class QuerySetConfig(DataConfig):
    """What to attribute to: the query dataset and how its gradients combine.

    Every attribution pipeline reads its query from here. ``path`` names a
    query index built earlier (by ``bergson build`` or another pipeline's
    query step); the gradient pipelines then score against it instead of
    building one from these dataset fields.
    """

    aggregation: Literal["mean", "sum", "none"] = "none"
    """How the query gradients are combined: one score column per query
    (``none``) or one target gradient (``mean`` or ``sum``)."""

    contrast: DataConfig | None = None
    """Control dataset subtracted from the aggregated query gradient, so scores
    measure the query loss minus the control loss. Needs ``aggregation`` mean
    or sum."""

    path: str = ""
    """Existing query index to use instead of building one from the dataset
    fields."""

    @classmethod
    def from_data(cls, data: DataConfig, **kwargs) -> "QuerySetConfig":
        """Build a query spec from an existing dataset spec."""
        return cls(
            **{f.name: getattr(data, f.name) for f in fields(DataConfig)}, **kwargs
        )

    def to_data(self) -> DataConfig:
        """The dataset spec alone, without the query-specific fields."""
        return DataConfig(**{f.name: getattr(self, f.name) for f in fields(DataConfig)})


@dataclass
class InversionConfig(Serializable):
    inversion: Inversion = "damped_inverse"
    """Eigenvalue function used to invert a Hessian with regularization.
    Setting ``c = damping_factor`` and ``λ`` for an eigenvalue:

    - "damped_inverse" (default): ``1 / (λ + c·mean(λ))`` — uniform Tikhonov
      damping.
    - "absolute_damped_inverse": ``1 / (λ + c)`` — the same damping using an
      absolute value.
    - "factored_tikhonov": damped inverse with the damping split across the
      activation (A) and gradient (G) Kronecker factors via the Martens &
      Grosse trace ratio ``π = sqrt(mean(λ_A) / mean(λ_G))``. Factored EKFAC
      only; falls back to ``damped_inverse`` for the dense autocorrelation
      Hessian, which has no Kronecker structure.
    - "pseudoinverse": ``1/λ`` where ``λ > c·mean(λ)``, else ``0`` (truncated
      Moore-Penrose pseudoinverse).
    - "tikhonov_filtered": ``λ / (λ² + α²)`` with ``α = c·mean(λ)`` — the
      Tikhonov filter factor / ridge solution ``(H² + α²I)⁻¹H``."""

    damping_factor: float = 0.1
    """Damping / truncation strength. See ``inversion``."""

    apply_batch_size: int = 2
    """Query gradients moved on-device and preconditioned at a time in the
    inverse application."""


@dataclass
class DistributedConfig(Serializable):
    """Configuration for multi-node computation."""

    nnode: int = 1
    """The number of nodes to use for computation."""

    nproc_per_node: int = field(default_factory=default_nproc_per_node)
    """The number of processes per node."""

    node_rank: int | None = None
    """The rank of the current node. If not set Bergson will attempt to infer
    it from environment variables."""

    device_map_auto: bool = False
    """Split the model's layers across every visible GPU in a single process,
    for a model too large for one GPU, since FSDP can't run forward-mode token
    influence and moves every layer's weights between GPUs on every batch.
    Only one GPU computes at a time, so this makes the model fit without making
    it faster. Sets ``nproc_per_node`` to 1."""

    def __post_init__(self):
        if self.device_map_auto:
            if self.nnode > 1:
                raise ValueError("device_map_auto runs on a single node.")
            self.nproc_per_node = 1

    @property
    def _node_rank(self) -> int:
        """Get the rank of the node from config or environment variables."""
        if self.node_rank is not None:
            return self.node_rank

        for var in ("SLURM_NODEID", "GROUP_RANK", "NODE_RANK"):
            if var in os.environ:
                return int(os.environ[var])

        if self.nnode == 1:
            return 0

        raise ValueError("Node rank not found. Set it with --node_rank.")

    @property
    def world_size(self) -> int:
        """Total number of processes across all nodes."""
        return self.nnode * self.nproc_per_node

    @property
    def start_rank(self) -> int:
        """Starting rank for processes on this node."""
        return self._node_rank * self.nproc_per_node

    @property
    def local_rank(self) -> int:
        """Local rank of the current process."""
        return int(os.environ.get("LOCAL_RANK", 0))

    @property
    def rank(self) -> int:
        """Rank of the current process."""
        return self.start_rank + self.local_rank


@dataclass
class ModelConfig(ABC):
    """Base config for model loading."""

    run_path: str = field(positional=True)
    """Directory to save results."""

    overwrite: bool = False
    """Whether to overwrite any existing index in the run path."""

    model: str = "EleutherAI/pythia-160m"
    """Name of the model to load."""

    precision: Literal["auto", "bf16", "fp16", "fp32", "fp64", "int4", "int8"] = "fp32"
    """Precision (dtype) to use for the model parameters."""

    revision: str | None = None
    """Revision of the model."""

    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    """Configuration for multi-node distributed computation."""

    fsdp: bool = False
    """Whether to use PyTorch Fully Sharded Data Parallel (FSDP)"""

    peft_init_kwargs: str = ""
    """peft.LoraConfig arguments for initializing a PEFT adapter on the
    base model in the format 'arg1=val1,arg2=val2'.
    Use | to separate list values, e.g. target_modules=q_proj|k_proj|v_proj."""

    model_kwargs: str = ""
    """HF Model kwargs for in the format 'arg1=val1,arg2=val2'."""

    moe_experts: str = ""
    """Comma-separated globs naming the experts of MoE layers, a module with fused
    expert parameters or an ``nn.ModuleList`` of experts, e.g.
    "model.layers.*.mlp.experts". Incompatible with ``attribute_tokens``."""

    logit_scale: float = 1.0
    """Multiply the output logits by this factor. Experimental, subject to removal."""


@dataclass
class LRScheduleConfig(Serializable):
    """Learning rate schedule configuration."""

    lr: float = 1e-5
    """The peak learning rate."""

    lr_scheduler_type: Literal[
        "linear",
        "cosine",
        "cosine_with_restarts",
        "polynomial",
        "constant",
        "constant_with_warmup",
    ] = "linear"
    """The learning rate scheduler type."""

    lr_start: float = 0.0
    """Initial learning rate at the beginning of warmup."""

    lr_end: float = 0.0
    """Final learning rate after decay (only available for polynomial)."""

    warmup_steps: float = 0
    """Number of warmup steps before applying base lr.
    A value >= 1 is an exact step count; a value in [0, 1)
    is interpreted as a fraction of total training steps."""

    num_cycles: float = 0.5
    """Number of cosine cycles (used by cosine and cosine_with_restarts).
    Default 0.5 gives a single half-cosine decay."""

    power: float = 1.0
    """Exponent for polynomial decay."""

    def get_schedule(self, num_steps: int):
        """Return a learning rate schedule function: step → lr.

        Supports HF-compatible scheduler types and an optional non-zero warmup
        start (``lr_start``).
        """
        if self.warmup_steps >= 1:
            warmup_steps = int(self.warmup_steps)
        else:
            warmup_steps = math.ceil(num_steps * self.warmup_steps)

        lr = self.lr
        lr_start = self.lr_start
        decay_steps = max(num_steps - warmup_steps, 1)

        def _warmup(step):
            """Linear warmup from lr_start to lr."""
            progress = step / max(warmup_steps, 1)
            return lr_start + (lr - lr_start) * progress

        match self.lr_scheduler_type:
            case "constant":
                return lambda step: lr
            case "constant_with_warmup":
                return lambda step: _warmup(step) if step < warmup_steps else lr
            case "linear":

                def lin_schedule(step):
                    if step < warmup_steps:
                        return _warmup(step)
                    progress = (step - warmup_steps) / decay_steps
                    return lr * (1 - progress)

                return lin_schedule
            case "cosine":

                def cos_schedule(step):
                    if step < warmup_steps:
                        return _warmup(step)
                    progress = (step - warmup_steps) / decay_steps
                    omega = math.pi * self.num_cycles * 2.0 * progress
                    return lr * 0.5 * (1 + math.cos(omega))

                return cos_schedule
            case "cosine_with_restarts":

                def cos_restart_schedule(step):
                    if step < warmup_steps:
                        return _warmup(step)
                    progress = (step - warmup_steps) / decay_steps
                    omega = math.pi * 2.0 * ((self.num_cycles * progress) % 1.0)
                    return lr * 0.5 * (1 + math.cos(omega))

                return cos_restart_schedule
            case "polynomial":

                def poly_schedule(step):
                    if step < warmup_steps:
                        return _warmup(step)
                    progress = (step - warmup_steps) / decay_steps
                    return (
                        self.lr_end + (lr - self.lr_end) * (1 - progress) ** self.power
                    )

                return poly_schedule
            case other:
                raise ValueError(f"Unknown lr_scheduler_type: {other!r}")


@dataclass
class AttributionConfig(ModelConfig, ABC):
    """Base config for attribution methods."""

    data: DataConfig = field(default_factory=DataConfig)
    """Specification of the data on which to build the index."""

    tokenizer: str = ""
    """Name of the tokenizer to use. If not set the model tokenizer is used."""

    drop_columns: bool = True
    """Only save the new dataset columns. If false, the original dataset
    columns will be saved as well."""

    max_tokens: int | None = None
    """Max tokens to process. If None, all tokens processed. Dataset only.
    This experimental feature may be removed in the future."""

    use_tf32_matmuls: bool = False
    """Set matmul precision to 'high'."""

    debug: bool = False
    """Whether to enable debug mode with additional logging."""

    def __post_init__(self):
        if self.use_tf32_matmuls:
            torch.set_float32_matmul_precision("high")


@dataclass
class TrainingConfig(AttributionConfig, Serializable):
    """Configuration for the Bergson trainer."""

    lr_schedule: LRScheduleConfig = field(default_factory=LRScheduleConfig)
    """Learning rate schedule configuration."""

    batch_size: int = 16
    """Batch size for both training and query streams.
    Adjust based on GPU memory."""

    num_epochs: int = 1
    """Number of full passes over the training data."""

    seed: int = 42
    """Random seed for dataset shuffling."""

    adam_beta1: float = 0.95
    """Beta1 for AdamW optimizer."""

    adam_beta2: float = 0.975
    """Beta2 for AdamW optimizer."""

    eps_root: float = 1e-17
    """Epsilon root for AdamW optimizer.

    Note for TrackStar attribution: Adam normalization with a non-zero
    eps_root is untested. We recommend setting it to zero."""

    adam_eps: float = 1e-8
    """Epsilon (outside the square root) for AdamW. MAGIC
    uses 1e-6."""

    loss_reduction: Literal["mean", "sum_of_means"] = "mean"
    """How the per-token training losses are reduced to a scalar.
    "mean" (default): mean over all valid tokens in the batch (standard).
    "sum_of_means": mean over each sample's tokens,
    then summed over the batch with no batch-size division — sensitive
    MAGIC/metagradients design choice (arXiv 2503.13751 App. D)."""

    optimizer: Literal["adamw", "muon", "sgd"] = "adamw"
    """Optimizer to use for the training steps. Muon is an efficient
    optimizer that can reduce memory usage and speed up training."""

    train_mode: bool = False
    """Enable ``.train()`` mode. Not certified MAGIC-safe."""

    save_optimizer_state: Literal["none", "last", "all"] = "none"
    """Which checkpoints' optimizer second moments to persist. AdamW only."""

    save_models: bool = False
    """Save the trained model (HF format, weights + tokenizer) to
    ``<run_path>/model``; ``validate`` saves the leave-k-out family to
    ``<run_path>/retrained/{base,subset_<i>}`` instead."""

    save_mode: SaveMode = "sqrt"
    """Checkpoint saving mode.

    - 'all' saves every checkpoint. This method uses O(N) space and O(N) time.
    - 'log' saves at a log-spaced interval, more frequently near the end of a training
      segment. Training is recursively divided into segments. This method uses O(log N)
      space and O(N log N) time.
    - 'sqrt' saves at a linearly-spaced interval, every sqrt(N) steps. This method uses
      O(sqrt N) space and O(N) time.
    - 'interval' saves every `save_interval` steps, plus the final state. Not
      supported by MAGIC.
    - 'final' only saves the final state. Not usable with MAGIC.

    The original MAGIC paper used 'log', but 'sqrt' is often a better choice when disk
    space is not a concern.
    """

    save_interval: int = 0
    """Checkpointing interval in steps for `save_mode: interval`."""

    weight_decay: float = 0.01
    """Weight decay coefficient for AdamW and Muon."""

    max_grad_norm: float | None = None
    """Clip gradients to this global norm before each optimizer step, matching
    HuggingFace Trainer's ``max_grad_norm``. ``None`` or ``0`` disables clipping."""

    grad_checkpointing: bool = False
    """Whether to use gradient checkpointing during the forward pass."""

    grad_accum_steps: int = 1
    """Number of micro-batches to split each (per-rank) training batch into,
    accumulating their gradients before a single optimizer step. The effective
    batch size is unchanged; peak memory drops to that of one micro-batch.

    Under dropout, changing this changes the shapes the masks are drawn for, so
    trajectories are not identical across values."""

    resume: bool = False
    """Resume a previously interrupted run from the last checkpoint."""

    wandb_project: str = "bergson"
    """Weights & Biases project name. The run will be logged to W&B if an API
    key is set, or otherwise to a local directory. Set to "" to disable."""

    def __post_init__(self):
        super().__post_init__()

        # TODO Lucia Quirke August: remove bwd-compat
        if isinstance(self.save_optimizer_state, bool):
            self.save_optimizer_state = "last" if self.save_optimizer_state else "none"


@dataclass
class MetasmoothnessConfig(TrainingConfig):
    """Config for empirical metasmoothness (arXiv 2503.13751, Def. 2).

    Trains three models with data weights ``1``, ``1 + h*v`` and ``1 + 2h*v``
    (``v ~ N(0, I)`` over docs) and scores the movement-weighted sign
    agreement of consecutive finite-difference derivatives in parameter
    space. Costs three trainings; no retraining bank. The metagradients
    authors select eps_root and lr by maximizing this metric."""

    fd_step: float = 0.1
    """Finite-difference step size for the data-weight perturbation."""

    direction_seed: int = 0
    """Seed for the random perturbation direction ``v``."""


@dataclass
class ValidationConfig(TrainingConfig, ABC):
    """Config for leave-k-out validation of attribution scores."""

    query: QuerySetConfig = field(
        default_factory=lambda: QuerySetConfig(split="train"),
    )
    """Query/eval dataset for the attribution target and how its gradients
    are combined before the MAGIC backward; ``none`` performs one backward
    per query. The dataset defaults to the training dataset."""

    subset_weight: float = 0.0
    """Training weight assigned to each subset's documents during the retrain
    (the rest stay at 1.0). ``0.0`` (default) is standard leave-k-out removal."""

    exclude_zero_scores: bool = False
    """When True, drop doc_ids with score == 0 from the validation
    permutation. These scores may be produced by items with fewer than
    2 tokens."""

    method: Union[LDSConfig, FilterConfig, WeightStepConfig] = tagged_subgroups(
        {"lds": LDSConfig, "filter": FilterConfig, "weight_step": WeightStepConfig},
        default="lds",
        tag="kind",
    )
    """Configuration for the selected validation method."""

    @classmethod
    def from_dict(cls, obj, drop_extra_fields=None):
        # TODO Lucia Quirke delete 12/2026
        obj = migrate_query_config(obj, legacy_key="query_method", default="none")
        return super().from_dict(
            migrate_validation_config(obj), drop_extra_fields=drop_extra_fields
        )


@dataclass
class RecallDataConfig(Serializable):
    """Identity of the cached synthetic-facts datasets used by ``recall``.

    Datasets are generated once per ``(num_people, seed, single_paraphrase)``
    and cached under ``data_dir`` with size-keyed names, e.g.
    ``statements_1000p_seed0.hf`` / ``questions_1000p_seed0.hf``, so runs are
    reproducible and datasets of different sizes coexist."""

    num_people: int = 1000
    """Number of synthetic people to generate facts for. Capped at the size
    of the first-name list (~9333 with the stock ``names/`` files)."""

    seed: int = 0
    """Seed for profile generation. Part of the dataset identity."""

    single_paraphrase: bool = False
    """Keep only one statement per person and field, so each question has
    exactly one gold document. By default every paraphrase template is kept
    and retrieving any of them counts as a hit."""

    data_dir: str = "data"
    """Directory containing the ``names/`` and ``templates/`` source lists,
    and where the generated ``*.hf`` datasets are cached."""


@dataclass
class RecallConfig(Serializable):
    """Config for evaluating attribution scores by synthetic factual recall."""

    run_path: str = field(positional=True)
    """Directory to save results."""

    scores: str = ""
    """Path to a directory written by ``score`` containing ``scores.bin``
    and ``info.json`` with one score column per question."""

    data: RecallDataConfig = field(default_factory=RecallDataConfig)
    """Identity of the synthetic facts datasets that were trained on and
    scored. Statement/question paths are derived from this so they cannot
    drift from what was scored."""

    k: int = 10
    """Cutoff for Recall@k."""

    higher_is_better: bool | None = None
    """True when a higher score means a stronger proponent of the query
    (e.g. influence functions). False for unrolled differentiation.

    ``None`` reads the orientation from the ``score_cfg`` saved in the
    ``scores`` directory."""


@dataclass
class AttentionConfig:
    """Config for splitting an attention module into head matrices."""

    num_heads: int = 0
    """Number of attention heads."""

    head_size: int = 0
    """Size of each attention head."""

    head_dim: int = 0
    """Axis index for `num_heads` in the weight matrix."""


@dataclass
class IndexConfig(AttributionConfig, Serializable):
    """Config for building the index and running the model/dataset pipeline."""

    projection_dim: int = 0
    """Dimension of the random projection for the index, or 0 to disable it."""

    include_bias: bool = False
    """Whether to include linear layers' bias gradients."""

    reshape_to_square: bool = False
    """Whether to reshape the gradients to a square matrix."""

    projection_type: Literal["normal", "rademacher", "hadamard"] = "rademacher"
    """Type of random projections to use for the gradients. ``hadamard`` needs
    ``projection_target: global``; see :mod:`bergson.collector.hadamard`."""

    # TODO Lucia Quirke: remove row_norm option in October 2026
    projection_scale: Literal["jl", "row_norm"] = "jl"
    """Scaling of the random projection entries.

    ``jl`` gives variance ``1/projection_dim``. ``row_norm`` normalizes each row
    over its input dimension; use it to score against an index built that way.
    Recorded in ``processor_config.yaml``."""

    projection_target: Literal["per_module", "global"] = "per_module"
    """Projection target. ``per_module`` does a double-sided random projection of
    each module gradient. ``global`` projects each module's flattened gradient with
    an independent right-side matrix and sums into one vector per example."""

    projection_seed: int | None = None
    """Seed of the random projection. ``trak`` gives each ensemble member its own
    seed."""

    token_batch_size: int = 2048
    """Batch size in tokens: a batch's longest document times its number of
    documents."""

    max_batch_size: int | None = None
    """Cap the number of documents per batch."""

    auto_batch_size: bool = False
    """Whether to automatically determine the optimal token batch size, and
    ``max_batch_size`` if it isn't set. Experimental feature only enabled for
    `build`."""

    grad_checkpointing: bool = False
    """Whether to rerun each layer in the backward pass rather than keep its
    activations, in gradient collection and Hessian fits. Lowers peak memory for
    long documents at the cost of a second forward pass."""

    optimizer_state: str = ""
    """Source for optimizer second moments used to normalize gradients.
    Either a local path (a checkpoint directory containing ``optimizer.pt``,
    or a path to an optimizer state file directly) or a Hugging Face URI
    ``hf://<repo>[@<revision>][/<path>]``.

    Note: Untested with the AdamW eps_root in the bergson trainer -
    consider setting this to 0 when using optimizer normalization."""

    loss_fn: Literal["ce", "kl", "log_odds"] = "ce"
    """Loss function to use."""

    loss_reduction: Literal["mean", "sum"] = "sum"
    """How the per-token losses of a document are reduced before the backward
    pass that produces its gradient.

    "sum" (default): sum over the document's valid tokens (no division), so
        the stored gradient is the sum of per-token gradients.
    "mean": divide by the document's valid-token count, so the stored
        gradient is length-normalized."""

    label_smoothing: float = 0.0
    """Label smoothing coefficient for cross-entropy loss. When > 0, prevents
    near-zero gradients for high-confidence predictions that can cause numerical
    instability."""

    split_attention_modules: list[str] = field(default_factory=list)
    """Modules to split into head matrices."""

    attention: AttentionConfig = field(default_factory=AttentionConfig)
    """Configuration for each attention module to be split into head matrices.
    Used for attention modules specified in `split_attention_modules`."""

    profile: bool = False
    """Whether to enable profiling during gradient collection.
    If true, by default the first 4 steps will be profiled."""

    filter_modules: str | None = None
    """If provided, a glob pattern to filter out modules from gradient collection.
    For example, "transformer.h.*.mlp.*" will exclude all MLP layers in a
    standard transformer architecture."""

    force_math_sdp: bool = False
    """Disable flash and memory-efficient SDPA backends, forcing the
    math-only kernel. Some models produce inconsistent gradients across
    different padding lengths when using optimized attention backends.
    Run `bergson test_model_configuration` to check whether your model
    needs this."""

    attribute_tokens: bool = False
    """Whether to compute per-token gradients instead of per-example.
    Incompatible with reduce mode."""

    modules: list[str] = field(default_factory=list)
    """Modules to use for the query. If empty, all modules will be used."""

    def __post_init__(self):
        super().__post_init__()
        if self.attribute_tokens and self.data.span_column:
            raise ValueError(
                "attribute_tokens and data.span_column both set a gradient row's "
                "unit; pick per-token or per-span attribution."
            )

    @property
    def partial_run_path(self) -> Path:
        """Temporary path to use while writing build artifacts."""
        return Path(self.run_path + ".part")


@dataclass
class TrackstarIndexConfig(IndexConfig):
    """IndexConfig for the Trackstar command, which uses random-projection
    compression and so defaults ``projection_dim`` to 16."""

    projection_dim: int = 16


@dataclass
class FaissConfig:
    """Configuration for FAISS index."""

    index_factory: str = "Flat"
    """
    The [FAISS index factory string](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index).

    Common FAISS factory strings:
        - "IVF1,SQfp16": exact nearest neighbors with brute force search and fp16.
            Valid for CPU or memmapped indices.
        - "IVF1024,SQfp16": approximate nearest neighbors with 1024 cluster centers
            and fp16. Fast approximate queries are produced at the cost of a slower
            initial index build.
        - "PQ6720": nearest neighbors with vector product quantization to 6720 elements.
            Reduces memory usage at the cost of accuracy.
    """

    mmap_index: bool = False
    """Whether to query the gradients on-disk."""

    max_train_examples: int | None = None
    """The maximum number of examples to train the index on.
        If `None`, all examples will be used."""

    batch_size: int = 1024
    """The batch size for pre-processing gradients."""

    num_shards: int = 1
    """The number of shards to build for an index.
        Using more shards reduces peak RAM usage."""

    nprobe: int = 10
    """The number of FAISS vector clusters to search if using ANN."""


@dataclass
class QueryConfig(Serializable):
    """Config for querying an existing gradient index."""

    index: str = ""
    """Path to the existing index."""

    model: str = ""
    """Model to use for the query. When not provided the model used to build the
    index is used."""

    text_field: str = "text"
    """Field to use for the query."""

    unit_norm: bool = True
    """Whether to unit normalize the query."""

    hessian_path: str | None = None
    """Path to a Hessian to precondition the gradients with. Two-sided
    preconditioning (H^(-1/2) applied to query and index) will be used
    if ``unit_norm`` is enabled."""

    ev_correction: bool = False
    """Use the corrected eigenvalues of a factored Hessian at ``hessian_path``
    (requires it to have been fit with ``HessianConfig.ev_correction=True``)."""

    inversion_cfg: InversionConfig = field(default_factory=InversionConfig)
    """How to invert the Hessian at ``hessian_path``."""

    device_map_auto: bool = False
    """Load the model onto multiple devices if necessary."""

    faiss: bool = False
    """Whether to use FAISS for the query."""

    faiss_cfg: FaissConfig = field(default_factory=FaissConfig)
    """FAISS index configuration, used only when ``faiss=True``."""

    top_k: int = 5
    """Number of top (and bottom) results to return per query."""

    record: str = ""
    """Path to a CSV file for recording query results. Each query appends
    its top and bottom results as rows with columns:
    query, direction, result, result_index, score."""


@dataclass
class PreprocessConfig(Serializable):
    """Config for gradient preprocessing, shared across build, reduce, and score."""

    unit_normalize: bool = False
    """Whether to unit normalize the gradients."""

    hessian_path: str | None = None
    """Path to a precomputed gradient processor. Set to apply Hessian approx."""

    ev_correction: bool = False
    """Use the corrected eigenvalues of a factored (EK-FAC) Hessian at
    ``hessian_path``, which must have been fit with
    ``HessianConfig.ev_correction=True``."""

    inversion_cfg: InversionConfig = field(default_factory=InversionConfig)
    """How to invert the (dense autocorrelation) Hessian at ``hessian_path``."""

    aggregation: Literal["mean", "sum", "none"] = "none"
    """Method for aggregating the gradients. In score, only query
    gradients will be aggregated."""

    normalize_aggregated_grad: bool = False
    """Whether to unit normalize the aggregated gradient. This has
    no effect on future relative score rankings but does affect score
    magnitudes."""


@dataclass
class CandidateConfig(Serializable):
    """Config for scoring only the rows an earlier run ranked highest."""

    scores: str = ""
    """Score directory of the earlier run, or the CSV from ``query --record``."""

    top_k: int = 0
    """Rows kept per query column, or per recorded query."""

    fraction: float = 0.0
    """Fraction of rows kept per query column. Set this or ``top_k``."""

    direction: Literal["proponents", "detractors"] = "proponents"
    """Which end of the earlier run's ranking to keep."""

    higher_is_better: bool | None = None
    """Orientation of the earlier run's scores. ``None`` reads its saved config."""


@dataclass
class ScoreConfig(Serializable):
    """Config for querying an index on the fly."""

    query_path: str = ""
    """Path to the existing query index."""

    score: Literal["nearest", "individual"] = "individual"
    """Method for scoring the gradients with the query.

    ``nearest``: compute each gradient's similarity to the most similar query
    gradient (the maximum score).
    ``individual``: compute a separate score for each query gradient."""

    batch_size: int = 1024
    """Batch size for processing the query dataset."""

    query_batch_size: int | None = None
    """Batch size for query scoring: each query batch is scored in its own
    pass over the training data. Requires score='individual' and
    aggregation='none'. When None, score all queries in one pass."""

    precision: Literal["auto", "bf16", "fp16", "fp32"] = "fp32"
    """Precision (dtype) to convert the query and index gradients to before
    computing the scores. If "auto", the model's gradient dtype is used."""

    query_rank: int | None = None
    """Set for an influence function using a factored Hessian such as
    EKFAC to truncate each module's preconditioned query gradient to
    the specified rank. This reduces the number of elements in each
    module's query from ``out * in`` to ``(out + in) * query_rank``."""

    query_full_svd: bool = False
    """Truncate query gradients with a full SVD (``torch.linalg.svd``)
    instead of the randomized ``torch.svd_lowrank``."""

    modules: list[str] = field(default_factory=list)
    """Modules to use for the query. If empty, all modules will be used."""

    higher_is_better: bool = True
    """True when a positive scoring item is a proponent of the query
    capability (e.g. in influence functions). False for unrolled
    differentiation."""

    token_influence: Literal["gradient", "output", "input", "input_slope"] = "output"
    """What each row scores with ``attribute_tokens``. ``output`` scores row
    ``t`` by the loss on token ``t + 1`` alone, the output token influence of
    Grosse et al. (2023). ``gradient`` scores row ``t`` by the per-token
    gradient at position ``t``, which is position ``t``'s effect on the loss of
    every later token. Both kinds of row sum to the per-example score, so
    without ``attribute_tokens`` or ``data.span_column`` the setting has no
    effect and the gradient path scores each example. ``input`` scores row
    ``t`` by how much the per-example score drops when token ``t``'s embedding
    is set to zero, Grosse et al.'s input token influence; ``input_slope``
    by how it changes as the embedding is scaled up, their Eq. 38. Input rows
    don't sum to the per-example score, so they need ``attribute_tokens``.
    Every mode but ``gradient`` runs forward-mode passes once per query
    column, so aggregate the query when you can, and needs an unprojected
    query and dot-product scoring. ``output`` costs one such pass per batch,
    ``input_slope`` adds a backward pass, and ``input`` reruns each document
    from every token on, about ``T / 2`` passes for a ``T``-token document."""

    input_window: int | None = None
    """With ``token_influence='input'``, recompute only this many positions
    from each zeroed token on, and estimate the change in the loss after them.
    Costs about ``input_window`` forward-mode passes per document and query
    column instead of ``T / 2``, plus a backward pass over the document.
    None recomputes every position."""

    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    """Score only the rows an earlier run ranked highest. The store then has one
    row per candidate; ``candidates.npy`` beside it holds their training rows."""


@dataclass
class AstraConfig(Serializable):
    """Refine a Kronecker-factored approximate Hessian's
    inverse-Hessian-vector products with ASTRA
    (https://arxiv.org/abs/2507.14740).

    Each query's ``x = (H + D)^-1 q`` is refined by momentum SGD on
    ``x^T (H + D) x / 2 - x^T q``, starting from the factored solution, with
    each step preconditioned by the damped Kronecker-factored inverse. ``H`` is
    the Gauss-Newton Hessian of the training loss, estimated on a random batch
    of training documents per step, and ``D`` is the damping of each
    module."""

    num_steps: int = 0
    """Steps per query; 0 scores the factored solution unchanged."""

    solver: Literal["sgd", "cg"] = "sgd"
    """``sgd`` is ASTRA's momentum SGD. ``cg`` runs preconditioned conjugate
    gradients on one batch of ``batch_size`` documents and ignores ``lr``,
    ``momentum`` and the decay."""

    loss_reduction: Literal["mean", "sum"] | None = None
    """Overrides ``index_cfg.loss_reduction`` in the Hessian-vector products.
    Used to replicate ASTRA; its theoretical interpretation is unclear."""

    factors_on_cpu: bool = False
    """Hold the Kronecker factors in CPU memory and move each module's to the GPU
    only to precondition it, lowering peak GPU memory for slower steps. ``sgd`` also
    holds the query and momentum there; ``cg`` holds the query, iterate, and
    residual there."""

    gpus_per_process: int = 1
    """GPUs each ASTRA process loads its model over, with transformers'
    ``device_map="auto"`` when above 1, for models too large for one GPU's forward
    and backward. ASTRA then runs one process per ``gpus_per_process`` visible
    GPUs, each loading the whole model, whatever ``nproc_per_node`` and ``fsdp``
    are for the other steps. Transformers divides the layers among a process's
    GPUs by parameter size and may place a small model on fewer of them."""

    share_documents: bool = False
    """The processes refine every query together, each holding a model replica
    that takes a share of every batch's documents and the factors of a share of
    the modules. Otherwise (outside FSDP) the processes split the queries."""

    lr: float = 0.01
    """Step size. Too large a step diverges; tune it by the logged objective."""

    momentum: float = 0.9

    batch_size: int = 16
    """Training documents per Hessian-vector product."""

    micro_batch_size: int = 16
    """Documents per forward pass within a batch; lower it to save memory."""

    lr_decay: float = 0.9
    """Factor the step size is multiplied by every ``lr_decay_interval`` steps."""

    lr_decay_interval: int = 100

    seed: int = 0
    """Seeds the training batches, which are drawn separately for each query."""

    checkpoint_interval: int = 0
    """Steps between saves of each query's solver state. Enables resuming runs.
    Resuming the run with ``num_steps`` updated to be <= the saved step
    saves the solution."""

    early_stop_window: int = 0
    """Stop a query once the mean objective over the last ``early_stop_window``
    steps is no more than ``early_stop_tol`` of its magnitude below the mean
    over the window before."""

    early_stop_tol: float = 0.01

    keep_best: bool = False
    """When true, return the SGD iterate with the lowest objective (evaluated on
    a fixed validation batch when ``val_batch_size > 0``, or on each step's
    batch otherwise). Disabled by default so stochastic mini-batch curvature
    noise does not bias iterate selection."""

    val_batch_size: int = 0
    """Fixed validation batch size for SGD iterate selection (``keep_best``) and
    early stopping. When 0, uses each step's training batch."""

    adam_optimizer_state: str = ""
    """Optimizer state of a training run that used Adam or AdamW, given as
    ``IndexConfig.optimizer_state`` is. When set, each weight's damping is
    ``adam_loss_scale * (sqrt(v_hat) + eps) * (1 / adam_lr_times_steps +
    adam_weight_decay)``, from the state's bias-corrected second moments
    ``v_hat``, in place of ``inversion_cfg``'s damping, and the solve starts
    from the factored solution with that damping. Needs
    ``adam_lr_times_steps``.

    A damping of one over the learning rate times the steps is that of plain
    SGD. Adam steps each weight by ``lr / (sqrt(v_hat) + eps)`` times its
    gradient, so with ``M = diag(sqrt(v_hat) + eps)`` and
    ``Ht = M^-1/2 H M^-1/2`` a training gradient moves the final weights by
    ``M^-1/2 (I - exp(-lr K Ht)) Ht^-1 M^-1/2`` times it after ``K`` steps
    (Bae et al. 2024, https://arxiv.org/abs/2405.12186, App. C). Replacing
    ``(1 - exp(-s t)) / s`` by ``1 / (s + 1 / t)`` gives
    ``(H + M / (lr K))^-1``."""

    adam_lr_times_steps: float = 0.0
    """The training run's learning rate summed over its optimizer steps."""

    adam_weight_decay: float | None = None
    """AdamW's weight decay, which adds ``adam_weight_decay * (sqrt(v_hat) +
    eps)`` to the damping. When ``None``, ASTRA-SOURCE takes it from the bergson
    run the checkpoints came from, if any; otherwise it is 0."""

    adam_loss_scale: float = 1.0
    """The loss ASTRA takes the Hessian of, over the loss the optimizer was
    given. ``v_hat`` is on the scale of the optimizer's gradients, so the
    damping is multiplied by this. For an optimizer given the mean loss over
    a batch's tokens it is about 1 with ``loss_reduction`` ``mean`` and the
    mean number of tokens in a document with ``sum``."""

    def __post_init__(self):
        if self.adam_optimizer_state and self.adam_lr_times_steps <= 0:
            raise ValueError("adam_optimizer_state needs adam_lr_times_steps > 0.")

    def adam_damping_scale(self) -> float:
        """The factor on ``sqrt(v_hat) + eps`` that gives each weight's damping."""
        return self.adam_loss_scale * (
            1 / self.adam_lr_times_steps + (self.adam_weight_decay or 0.0)
        )


@dataclass
class ApproxUnrollingConfig(Serializable):
    """Config for approximate unrolling of the influence function."""

    checkpoints: list[str] = field(default_factory=list)
    """List of training checkpoint paths (HF model ids or local dirs) to use for
    approximating."""

    model_path: str | None = None
    """Path to the model used for the training checkpoints."""

    segments: int = 3
    """Number of segments to split the training trajectory into for approximation.
    Must divide len(checkpoints)."""

    lr: float = 1e-5
    """Learning rate to use for the approximate unrolling optimization."""

    lr_list: list[float] = field(default_factory=list)
    """Per-segment average LR; length must == segments. If empty,
    inferred from the training run's log_history.json."""

    step_size_list: list[int] = field(default_factory=list)
    """Per-segment optimizer step count; length must == segments. If
    empty, inferred from per-checkpoint step counts."""

    momentum: float | None = None
    """SGD heavy-ball momentum beta; scales lr*steps by 1/(1-beta) (Bae et al.
    2024, App. D.2). When ``None`` it's derived from the run if present or set
    to 0.0."""

    use_adam_preconditioner: bool = False
    """Optimizer-preconditioned SOURCE (Bae et al. 2024, App. C): set when the
    run was trained with Adam/AdamW. Needs each checkpoint dir's
    ``optimizer.pt``."""

    inversion_cfg: InversionConfig = field(default_factory=InversionConfig)
    """Inversion for the Adam SOURCE variant's EK-FAC inverse - the SGD
    variant and ASTRA-SOURCE have no use for it."""

    query: QuerySetConfig = field(default_factory=QuerySetConfig)
    """Query dataset and aggregation; gradients are computed at the final
    checkpoint. ``none`` produces one score column per query."""

    query_batch_size: int | None = None
    """Batch size for per-segment query scoring (see
    ScoreConfig.query_batch_size)."""

    query_rank: int | None = None
    """Rank to truncate each segment's query gradients to for scoring (see
    ScoreConfig.query_rank)."""

    query_full_svd: bool = False
    """Truncate with a full SVD (see ScoreConfig.query_full_svd)."""

    token_influence: Literal["gradient", "output", "input", "input_slope"] = "output"
    """What each row scores with ``attribute_tokens`` (see
    ScoreConfig.token_influence)."""

    input_window: int | None = None
    """Positions to recompute per token with ``token_influence='input'`` (see
    ScoreConfig.input_window)."""

    astra: AstraConfig = field(default_factory=AstraConfig)
    """ASTRA-SOURCE (Wang et al. 2025, App. C) when ``num_steps > 0``: each
    segment's ``(1 - exp(-lr K G)) G^-1`` becomes ``(G + 1 / (lr K))^-1``, solved
    by ASTRA at the mean of the segment's checkpoint weights. ``astra.lr``
    multiplies each segment's damping ``1 / (lr K)`` to give its step size.

    With ``use_adam_preconditioner`` the damping is ``M / (lr K)``, plus
    ``astra.adam_weight_decay * M``, for ``M = diag(sqrt(v_hat) + eps)`` from
    the segment's mean second moments. It is multiplied by
    ``astra.adam_loss_scale``, and ``astra.lr`` multiplies its mean over the
    weights to give the step size."""


@dataclass
class HessianConfig(Serializable):
    """Config for reducing the gradients."""

    method: Literal["kfac", "tkfac", "shampoo", "foof", "autocorrelation"]
    """Method for approximating the Hessian."""

    ev_correction: bool = False
    """Whether to additionally compute eigenvalue correction."""

    hessian_dtype: Literal["bf16", "fp16", "fp32", "fp64"] = "fp32"
    """Precision (dtype) for Hessian-approximation accumulation: the covariance
    collectors and the EK-FAC eigenvalue-correction (lambda) collector both
    accumulate in this dtype. Eigendecomposition always runs internally in
    fp64 and stores results in this dtype."""

    use_dataset_labels: bool = False
    """Whether to use dataset labels for Hessian (empirical Fisher) approximation.
    If false, labels are sampled from the model's predictions at the positions
    that have a dataset label."""

    module_partitions: int = 1
    """Fit the factored methods in this many module groups, one pass per group,
    merging the shard files afterwards; raise it when the factors do not fit."""

    checkpoint_interval: int = 0
    """Documents between saves of the fit's running sums. Enables resuming an
    interrupted fit with ``--resume``; 0 disables saving."""

    local_factor_memory: float = 0.0
    """Sets the fraction of each GPU's memory a fit on multiple GPUs uses to keep some
    module's factors on-device. Using a larger fraction improves speed but increases
    memory usage."""


@dataclass
class LissaConfig(Serializable):
    """Estimate each query's ``(G + damping I)^-1 q`` with LiSSA
    (https://arxiv.org/abs/1602.03943), the estimator of Bae et al.
    (https://arxiv.org/abs/2209.05364).

    The estimate is the truncated series ``sum_t (I - (G + damping I) / scale)^t q
    / scale``, averaged over ``repeats`` runs, where ``G`` is the Gauss-Newton
    Hessian of the training loss estimated on a random batch of training
    documents per term."""

    query: QuerySetConfig = field(default_factory=QuerySetConfig)
    """Query dataset and aggregation. ``none`` produces one score column
    per query."""

    damping: float = 0.01
    """Added to every eigenvalue of ``G``."""

    scale: float = 100.0
    """Divides the damped Hessian. The series converges only when ``scale``
    exceeds half the largest eigenvalue of the damped Hessian."""

    depth: int = 5000
    """Terms of the series."""

    repeats: int = 5
    """Independent estimates averaged per query."""

    batch_size: int = 16
    """Training documents per Hessian-vector product."""

    micro_batch_size: int = 16
    """Documents per forward pass within a batch; lower it to save memory."""

    seed: int = 0
    """Seeds the training batches, which are drawn separately for each query."""

    resume: bool = False
    """Skip pipeline steps whose output directory already exists."""


@dataclass
class HessianPipelineConfig:
    """Config for the Hessian-preconditioned influence pipeline."""

    query: QuerySetConfig = field(default_factory=QuerySetConfig)
    """Query dataset and aggregation. ``none`` produces one score column
    per query."""

    inversion_cfg: InversionConfig = field(default_factory=InversionConfig)
    """How to invert the fitted EKFAC Hessian when applying it to the query."""

    astra: AstraConfig = field(default_factory=AstraConfig)
    """Refine the inverse-Hessian-vector products iteratively before scoring."""

    resume: bool = False
    """Skip pipeline steps whose output directory already exists."""

    precondition_index: bool = False
    """Apply ``H^-1/2`` to both the training and query gradients before they are
    projected, and score by their dot product (P-SIFT). Needs
    ``projection_target: global``."""

    stats_sample_size: int | None = 100_000
    """Fit the Hessian approximation on at most this many shuffled training
    documents. Set to None or 0 for the full dataset."""

    save_low_rank_queries: bool = False
    """Save only preconditioned and truncated query factors of rank
    `score_cfg.query_rank`. Requires unprojected queries."""


@dataclass
class MixConfig(Serializable):
    """Config for mixing two autocorrelation hessians."""

    query_path: str = ""
    """Directory containing the query autocorrelation hessian
    (a saved GradientProcessor)."""

    index_path: str = ""
    """Directory containing the index autocorrelation hessian
    (a saved GradientProcessor)."""

    output_path: str = ""
    """Directory to write the mixed hessian to."""

    target_downweight_components: int = 1000
    """Number of gradient components to downweight via automatic lambda
    selection (§A.1.3 of Chang et al., 2024). The mixing coefficient is
    computed so that the sorted singular-value curves of the query and
    index hessians intersect at this component. Typical value is
    ~1000 out of ~65K total components."""


@dataclass
class TrackstarConfig:
    """Config for the trackstar pipeline query dataset."""

    query: QuerySetConfig = field(default_factory=QuerySetConfig)
    """Query dataset and aggregation. ``none`` produces one score column
    per query."""

    preprocess_cfg: PreprocessConfig = field(default_factory=PreprocessConfig)

    score_cfg: ScoreConfig = field(default_factory=ScoreConfig)

    target_downweight_components: int = 1000
    """Number of gradient components to downweight via automatic lambda
    selection (§A.1.3 of Chang et al., 2024). The mixing coefficient is
    computed so that the sorted singular-value curves of the query and
    index hessians intersect at this component. Typical value is
    ~1000 out of ~65K total components."""

    mix_hessians: bool = True
    """Mix the query and value autocorrelation hessians (§A.1.3 of Chang
    et al., 2024) before preconditioning. Disable to precondition with the
    value (train) hessian alone and skip the query hessian entirely, e.g.
    when query and train data are IID and the query set is too small for a
    reliable hessian estimate."""

    stats_sample_size: int | None = 10_000
    """Number of examples to use for estimating the autocorrelation Hessian
    in the trackstar pipeline's hessian-fitting steps. Set to None to use
    the full dataset."""

    resume: bool = False
    """Skip pipeline steps whose output directory already exists."""

    checkpoint_interval: int = 0
    """Documents between saves of a Hessian fit's running sums, so ``--resume``
    continues an interrupted fit; 0 disables saving."""


@dataclass
class TrakConfig:
    """Config for TRAK pipeline: random-projected
    gradients preconditioned with an inverse Gram matrix and the negative
    log-odds loss function. Optionally averaged over independently
    trained checkpoints."""

    query: QuerySetConfig = field(default_factory=QuerySetConfig)
    """Query dataset and aggregation. ``none`` produces one score column
    per query."""

    preprocess_cfg: PreprocessConfig = field(
        default_factory=lambda: PreprocessConfig(
            inversion_cfg=InversionConfig(damping_factor=0.0)
        )
    )
    """Note that ``unit_normalize`` is ignored."""

    score_cfg: ScoreConfig = field(default_factory=ScoreConfig)

    checkpoints: list[str] = field(default_factory=list)
    """Independently trained model checkpoints to ensemble; member ``i`` is
    projected with seed ``projection_seed + i`` (``i`` when no seed is set).
    When not set ``index_cfg.model`` is used."""

    stats_sample_size: int | None = None
    """Number of training examples to fit the Gram on. ``None`` (default)
    uses the whole training set."""

    loss_batch_size: int = 32
    """Batch size when computing ``p_i``."""

    resume: bool = False
    """Skip pipeline steps whose output directory already exists."""

    checkpoint_interval: int = 0
    """Documents between saves of the Gram's running sums, so ``--resume``
    continues an interrupted fit; 0 disables saving."""
