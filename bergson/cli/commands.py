"""CLI command definitions.

Each command is a thin dataclass that validates, persists its ``config.yaml``,
and dispatches. They live here rather than in ``__main__`` so pipelines can
import lower-level commands for config serialization without importing the
corresponding CLI entrypoint.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, cast

from simple_parsing import Serializable
from simple_parsing.helpers.serialization import register_decoding_fn

from ..build import build
from ..config.config import (
    ApproxUnrollingConfig,
    HessianConfig,
    HessianPipelineConfig,
    IndexConfig,
    LissaConfig,
    MetasmoothnessConfig,
    MixConfig,
    PreprocessConfig,
    QueryConfig,
    RecallConfig,
    ScoreConfig,
    TrackstarConfig,
    TrackstarIndexConfig,
    TrainingConfig,
    TrakConfig,
    ValidationConfig,
)
from ..config.config_io import save_run_config
from ..config.validation import LDSConfig, migrate_query_config
from ..diagnose import DiagnoseConfig, diagnose
from ..gnh_unroll.cli import GnhUnrollConfig, run_gnh_unroll
from ..hessians.hessian_approximations import approximate_hessians
from ..magic import MagicConfig, run_magic
from ..magic.metasmoothness import run_metasmoothness
from ..process_grads import mix_autocorrelation_matrices
from ..query.query_index import query
from ..recall.recall import run_recall
from ..score.score import score_dataset
from ..training.run import run_training
from ..utils.step_state import prepare_step
from ..utils.worker_utils import validate_run_path
from ..validate import evaluate_retrained, run_validation

register_decoding_fn(cast(type, str | list[str]), lambda v: v)


@dataclass
class ApproxUnrolling(Serializable):
    """Run the SOURCE (approximate unrolling) training-data attribution pipeline.

    Runs from per-checkpoint Hessian precompute through per-segment scoring and
    aggregation into ``<run>/scores/``. See
    :mod:`bergson.approx_unrolling.pipeline` for the step list.
    """

    index_cfg: IndexConfig

    hessian_cfg: HessianConfig

    approx_unrolling_cfg: ApproxUnrollingConfig

    # TODO Lucia Quirke delete 12/2026
    @classmethod
    def from_dict(cls, obj, drop_extra_fields=None):
        obj = dict(obj)
        if isinstance(obj.get("approx_unrolling_cfg"), dict):
            sub = obj["approx_unrolling_cfg"]
            obj["approx_unrolling_cfg"] = migrate_query_config(
                sub, legacy_key="query_aggregation", default="mean"
            )
        return super().from_dict(obj, drop_extra_fields=drop_extra_fields)

    def execute(self):
        from ..approx_unrolling.pipeline import approx_unrolling_pipeline

        save_run_config(self, self.index_cfg.run_path)
        approx_unrolling_pipeline(
            self.index_cfg,
            self.hessian_cfg,
            self.approx_unrolling_cfg,
        )


@dataclass
class Build(Serializable):
    """Build a gradient index."""

    index_cfg: IndexConfig

    preprocess_cfg: PreprocessConfig

    def execute(self):
        """Build the gradient index."""
        validate_run_path(self.index_cfg)

        save_run_config(self, self.index_cfg.partial_run_path)
        build(self.index_cfg, self.preprocess_cfg)


@dataclass
class Influence(Serializable):
    """Run the Hessian-preconditioned influence pipeline end-to-end."""

    index_cfg: IndexConfig

    hessian_cfg: HessianConfig

    score_cfg: ScoreConfig

    preprocess_cfg: PreprocessConfig

    hessian_pipeline_cfg: HessianPipelineConfig

    # TODO Lucia Quirke delete 12/2026
    @classmethod
    def from_dict(cls, obj, drop_extra_fields=None):
        obj = dict(obj)
        if isinstance(obj.get("hessian_pipeline_cfg"), dict):
            sub = obj["hessian_pipeline_cfg"]
            obj["hessian_pipeline_cfg"] = migrate_query_config(
                sub, legacy_key="query_aggregation", default="mean"
            )
        return super().from_dict(obj, drop_extra_fields=drop_extra_fields)

    def execute(self):
        from ..hessians.pipeline import hessian_pipeline

        save_run_config(self, self.index_cfg.run_path)
        hessian_pipeline(
            self.index_cfg,
            self.hessian_cfg,
            self.score_cfg,
            self.preprocess_cfg,
            self.hessian_pipeline_cfg,
        )


# TODO Lucia Quirke delete 12/2026
@dataclass
class Ekfac(Influence):
    """Deprecated name of ``influence``."""

    def execute(self):
        warnings.warn(
            "The `ekfac` command is deprecated; use `influence`",
            FutureWarning,
            stacklevel=2,
        )
        Influence(
            self.index_cfg,
            self.hessian_cfg,
            self.score_cfg,
            self.preprocess_cfg,
            self.hessian_pipeline_cfg,
        ).execute()


@dataclass
class Hessian(Serializable):
    """Approximate Hessian matrices using KFAC or EKFAC."""

    hessian_cfg: HessianConfig
    index_cfg: IndexConfig

    resume: bool = False
    """Skip the fit when its output exists, and continue an interrupted fit
    saved with ``checkpoint_interval``."""

    def execute(self):
        """Compute Hessian approximation."""
        run_path = self.index_cfg.run_path
        if self.resume:
            # A checkpointed fit picks up from its interrupted output.
            resumable = self.hessian_cfg.checkpoint_interval > 0
            if not prepare_step(run_path, resume=True, resumable=resumable):
                print(f"Skipping (already complete at {run_path})")
                return
        else:
            validate_run_path(self.index_cfg)
        save_run_config(self, self.index_cfg.partial_run_path)
        approximate_hessians(self.index_cfg, self.hessian_cfg)


@dataclass
class Lissa(Serializable):
    """Run LiSSA influence (damped Gauss-Newton Hessian) end-to-end."""

    index_cfg: IndexConfig

    score_cfg: ScoreConfig

    preprocess_cfg: PreprocessConfig

    lissa_cfg: LissaConfig

    def execute(self):
        from ..hessians.lissa import lissa_pipeline

        save_run_config(self, self.index_cfg.run_path)
        lissa_pipeline(
            self.index_cfg, self.score_cfg, self.preprocess_cfg, self.lissa_cfg
        )


def validate_run_scores(cfg: ValidationConfig):
    """Run ``validate`` on ``<run_path>/scores`` with ``cfg``'s training options."""
    run_path = Path(cfg.run_path)
    base = run_path / "retrained" / "base"
    shared = {
        k: v
        for k, v in cfg.to_dict().items()
        if k in ValidationConfig.__dataclass_fields__
    }
    Validate.from_dict(
        shared
        | {
            "scores": str(run_path / "scores"),
            "baseline_model": str(base) if base.exists() else "",
            "resume": True,
        }
    ).execute()
    # The validation step wrote its own config over this run's.
    save_run_config(cfg, run_path)


@dataclass
class GnhUnroll(GnhUnrollConfig):
    """Run unrolled Gauss-Newton attribution through an AdamW training run."""

    cli_name: ClassVar[str] = "gnh-unroll"

    def execute(self):
        run_gnh_unroll(self)


@dataclass
class Magic(MagicConfig):
    """Run MAGIC attribution."""

    def execute(self):
        """Run MAGIC attribution, then validate the scores unless skipped."""
        run_magic(self)
        if not self.skip_validation:
            validate_run_scores(self)


@dataclass
class Metasmoothness(MetasmoothnessConfig):
    """Estimate empirical metasmoothness (arXiv 2503.13751, Def. 2) of the
    MAGIC training configuration via three perturbed-data-weight trainings."""

    def execute(self):
        save_run_config(self, self.run_path)
        run_metasmoothness(self)


@dataclass
class Mix(MixConfig):
    """Mix two autocorrelation hessians into a single GradientProcessor.

    Loads autocorrelation hessians from ``query_path`` and ``index_path``,
    computes a mixing coefficient via the §A.1.3 procedure of Chang et al.
    (2024), and writes the mixed GradientProcessor to ``output_path``.
    """

    def execute(self):
        if not self.query_path or not self.index_path or not self.output_path:
            raise ValueError(
                "mix requires --query_path, --index_path, and --output_path to be set."
            )
        save_run_config(self, self.output_path)
        mix_autocorrelation_matrices(
            query_path=self.query_path,
            index_path=self.index_path,
            output_path=self.output_path,
            target_downweight_components=self.target_downweight_components,
        )


@dataclass
class Query(QueryConfig):
    """Query an existing gradient index."""

    def execute(self):
        """Query an existing gradient index."""
        query(self)


@dataclass
class Recall(RecallConfig):
    """Evaluate attribution scores by synthetic factual recall (MRR, Recall@k)."""

    def execute(self):
        """Run the recall evaluation."""
        assert self.scores, "Path to attribution scores must be provided."
        save_run_config(self, self.run_path)
        run_recall(self)


@dataclass
class Reduce(Serializable):
    """Reduce a gradient index."""

    index_cfg: IndexConfig

    preprocess_cfg: PreprocessConfig

    def execute(self):
        """Reduce a gradient index."""
        if self.index_cfg.projection_dim != 0:
            print(f"Using a projection dimension of {self.index_cfg.projection_dim}. ")

        validate_run_path(self.index_cfg)
        save_run_config(self, self.index_cfg.partial_run_path)
        build(self.index_cfg, self.preprocess_cfg)


@dataclass
class Score(Serializable):
    """Score a dataset against an existing gradient index."""

    score_cfg: ScoreConfig

    index_cfg: IndexConfig

    preprocess_cfg: PreprocessConfig

    def execute(self):
        """Score a dataset against an existing gradient index."""
        assert self.score_cfg.query_path

        if self.index_cfg.projection_dim != 0:
            print(f"Using a projection dimension of {self.index_cfg.projection_dim}. ")

        if not self.score_cfg.resume or Path(self.index_cfg.run_path).exists():
            validate_run_path(self.index_cfg)
        save_run_config(self, self.index_cfg.partial_run_path)
        score_dataset(self.index_cfg, self.score_cfg, self.preprocess_cfg)


@dataclass
class Trackstar(Serializable):
    """Run hessians, build, and score as a single pipeline."""

    # Trackstar uses random-projection compression, so override the default
    # projection_dim of 0.
    index_cfg: TrackstarIndexConfig

    trackstar_cfg: TrackstarConfig

    # TODO Lucia Quirke delete 12/2026
    @classmethod
    def from_dict(cls, obj, drop_extra_fields=None):
        obj = dict(obj)
        if isinstance(obj.get("trackstar_cfg"), dict):
            sub = obj["trackstar_cfg"]
            obj["trackstar_cfg"] = migrate_query_config(
                sub,
                legacy_key=None,
                default=(sub.get("preprocess_cfg") or {}).get("aggregation", "none"),
            )
        return super().from_dict(obj, drop_extra_fields=drop_extra_fields)

    def execute(self):
        from .trackstar import trackstar

        save_run_config(self, self.index_cfg.run_path)
        trackstar(self.index_cfg, self.trackstar_cfg)


@dataclass
class Trak(Serializable):
    """Run TRAK: projected-gradient Gram, whitened query index, scoring and
    ``(1 - p)`` weighting as a single pipeline."""

    # TRAK uses random-projection compression, so override the default
    # projection_dim of 0.
    index_cfg: TrackstarIndexConfig

    trak_cfg: TrakConfig

    # TODO Lucia Quirke delete 12/2026
    @classmethod
    def from_dict(cls, obj, drop_extra_fields=None):
        obj = dict(obj)
        if isinstance(obj.get("trak_cfg"), dict):
            sub = obj["trak_cfg"]
            obj["trak_cfg"] = migrate_query_config(
                sub,
                legacy_key=None,
                default=(sub.get("preprocess_cfg") or {}).get("aggregation", "none"),
            )
        return super().from_dict(obj, drop_extra_fields=drop_extra_fields)

    def execute(self):
        from .trak import trak

        save_run_config(self, self.index_cfg.run_path)
        trak(self.index_cfg, self.trak_cfg)


@dataclass
class Train(TrainingConfig):
    """Train a model."""

    def execute(self):
        """Train the model."""
        run_training(self)


@dataclass
class Test_Model_Configuration:
    """Test gradient consistency across padding and batch composition.

    Tests whether a model produces consistent gradients regardless of how
    documents are batched together. If inconsistencies are found, recommends
    using --force_math_sdp on build/score/trackstar commands."""

    diagnose_cfg: DiagnoseConfig

    def execute(self):
        """Run the diagnostic."""
        diagnose(self.diagnose_cfg)


@dataclass
class Validate(ValidationConfig):
    """Run leave-k-out validation of attribution scores."""

    scores: str = ""
    """Path to saved attribution scores for validation."""

    baseline_model: str = ""
    """Optional path to baseline model trained on the full dataset."""

    def execute(self):
        """Run the validation."""
        can_build_without_scores = (
            isinstance(self.method, LDSConfig)
            and self.method.subsets == "retrain"
            and not self.exclude_zero_scores
        )
        assert self.scores or can_build_without_scores, (
            "Path to attribution scores must be provided unless method is lds with "
            "subsets: retrain and exclude_zero_scores: false."
        )

        if isinstance(self.method, LDSConfig) and self.method.subsets == "bank":
            evaluate_retrained(self, self.method.paths, score_path=self.scores)
        else:
            run_validation(
                self, score_path=self.scores, baseline_model=self.baseline_model
            )
