import shutil
import warnings
from functools import partial
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from datasets import Dataset
from peft import (
    PeftConfig,
    PeftModel,
    PeftType,
    get_peft_model,
    get_peft_model_state_dict,
)
from peft.mapping import PEFT_TYPE_TO_CONFIG_MAPPING
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import init_device_mesh
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
)
from transformers.utils.quantization_config import Mxfp4Config

from bergson.config.config import (
    AttributionConfig,
    DataConfig,
    IndexConfig,
    ModelConfig,
)
from bergson.data import (
    load_data_string,
    tokenize,
    tokenize_and_chunk,
)
from bergson.format import apply_format
from bergson.gradients import GradientProcessor, Normalizer
from bergson.moe import expand_moe, expert_layers
from bergson.moe.batched_experts import EXPERT_DTYPE_ATTR
from bergson.training.shard_load import ShardReader, lora_init, materialize_buffers
from bergson.utils import assert_type, get_layer_list, weighted_causal_lm_ce
from bergson.utils.utils import get_device, simple_parse_kwargs_string

BIG_NUM = np.iinfo(np.int64).max


def validate_run_path(index_cfg: IndexConfig):
    """Validate the run path."""
    if index_cfg.distributed.rank != 0:
        return

    for path in [Path(index_cfg.run_path), Path(index_cfg.partial_run_path)]:
        if not path.exists():
            continue

        if index_cfg.overwrite:
            shutil.rmtree(path)
        else:
            raise FileExistsError(
                f"Run path {path} already exists. Use --overwrite to overwrite it."
            )


def create_processor(
    model: PreTrainedModel | PeftModel,
    cfg: IndexConfig,
    target_modules: set[str] | None = None,
) -> GradientProcessor:
    """Handle processor creation and normalizer loading."""
    rank = cfg.distributed.rank

    normalizers: dict[str, Normalizer] = {}
    if cfg.optimizer_state:
        from bergson.utils.load_from_optimizer import load_from_optimizer

        normalizers = load_from_optimizer(
            model,
            cfg.optimizer_state,
            include_bias=cfg.include_bias,
            target_modules=target_modules,
        )

    processor = processor_for(cfg, normalizers)
    if rank == 0:
        processor.save(cfg.partial_run_path)

    return processor


def processor_for(
    cfg: IndexConfig, normalizers: Mapping[str, Normalizer] | None = None
) -> GradientProcessor:
    """The processor ``cfg`` describes."""
    return GradientProcessor(
        normalizers or {},
        projection_dim=cfg.projection_dim or None,
        reshape_to_square=cfg.reshape_to_square,
        projection_type=cfg.projection_type,
        projection_scale=cfg.projection_scale,
        projection_target=cfg.projection_target,
        include_bias=cfg.include_bias,
        projection_seed=cfg.projection_seed,
    )


def apply_force_math_sdp(cfg: ModelConfig) -> None:
    """Disable flash and memory-efficient SDPA backends when requested.

    Forces the math-only SDPA kernel, which produces consistent gradients
    across different padding lengths and batch compositions.
    """
    if not getattr(cfg, "force_math_sdp", False):
        return

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    print("force_math_sdp: disabled flash and memory-efficient SDPA backends")


def extract_peft_target_modules(model) -> set[str]:
    """Extract adapter module names from a PeftModel."""
    target_modules: set[str] = set()
    peft_state_dict = get_peft_model_state_dict(model=model)
    for adapter in model.peft_config.keys():  # type: ignore
        for name in list(peft_state_dict.keys()):
            prefix = name.removesuffix(".weight")
            processed_name = f"{prefix}.{adapter}".removeprefix("base_model.")
            try:
                model.get_submodule(processed_name)
                target_modules.add(processed_name)
            except AttributeError:
                print(
                    f"Adapter parameter '{processed_name}'" " not found in the model."
                )
    return target_modules


def apply_logit_scale(model, scale: float):
    if scale == 1.0:
        return model

    head = model.get_output_embeddings()
    if head is None:
        raise ValueError(
            f"logit_scale={scale} was requested but {type(model).__name__} has no "
            "output embeddings to hook; it is not a causal language model."
        )
    head.register_forward_hook(lambda _module, _inputs, output: output * scale)
    return model


def stores_mxfp4_weights(model: str, **config_kwargs) -> bool:
    """Whether the checkpoint stores MXFP4-quantized weights, as gpt-oss does."""
    config = AutoConfig.from_pretrained(model, **config_kwargs)
    quantization = getattr(config, "quantization_config", None)
    if quantization is None:
        return False
    if not isinstance(quantization, dict):
        quantization = quantization.to_dict()
    return quantization.get("quant_method") == "mxfp4"


def store_experts_as_in_checkpoint(model: nn.Module, reader: ShardReader) -> None:
    """Give the experts that run in batches the dtype the checkpoint stores them in
    when it is narrower than ``model``'s, so FSDP keeps and sends fewer bytes.

    They are converted back a group at a time to be multiplied, so the model
    computes the same outputs."""
    experts = set()
    for layer in expert_layers(model):
        setattr(layer.router, EXPERT_DTYPE_ATTR, layer.dtype)
        experts.update(layer.parameters())
    for path, param in model.named_parameters():
        if param not in experts:
            continue
        stored = reader.stored_dtype(path)
        if stored and torch.promote_types(stored, param.dtype) == param.dtype:
            param.data = param.data.to(stored)


def check_on_gpus(model: PreTrainedModel | PeftModel):
    """Raise if part of the model is offloaded to the CPU or disk."""
    offloaded = {"cpu", "disk"} & set(getattr(model, "hf_device_map", {}).values())
    # Offloading reloads each weight before its module runs, which would replace
    # the weight that carries a forward-mode query direction, and would move
    # every offloaded weight to a GPU on every batch.
    if offloaded and torch.cuda.is_available():
        raise ValueError(
            f"device_map_auto offloaded part of the model to "
            f"{', '.join(sorted(offloaded))}. Use more GPUs or a lower precision."
        )


def setup_model_and_peft(
    cfg: ModelConfig,
    device_map_auto: bool = False,
    apply_fsdp: bool = True,
    meta_init: bool = False,
    load_slices: bool = True,
    batched_experts: bool = False,
    **model_kwargs,
) -> tuple[PreTrainedModel | PeftModel, set | None]:
    """Handle model loading, quantization, FSDP, and PEFT detection

    ``batched_experts`` says the caller only runs the model with a collector that
    runs MoE experts in batches, which lets FSDP hold them in their stored dtype."""
    apply_force_math_sdp(cfg)
    original_model_kwargs = dict(model_kwargs)

    local_rank = cfg.distributed.local_rank

    match cfg.precision:
        case "bf16":
            dtype = torch.bfloat16
        case "fp16":
            dtype = torch.float16
        case "fp32":
            dtype = torch.float32
        case "fp64":
            dtype = torch.float64
        case "int4" | "int8":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        case "auto":
            dtype = "auto"
        case other:
            raise ValueError(f"Unsupported precision: {other}")

    # Common configuration
    if device_map_auto or cfg.distributed.device_map_auto:
        if cfg.fsdp:
            raise ValueError("device_map_auto and fsdp are mutually exclusive.")
        device_map = "auto"
    elif cfg.fsdp or not torch.cuda.is_available():
        device_map = "cpu"
    else:
        device_map = {"": get_device(local_rank)}

    quantization_config = None
    if cfg.precision in ("int4", "int8"):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=cfg.precision == "int4",
            load_in_8bit=cfg.precision == "int8",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_storage=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    # Determine base model path and whether we're loading a pretrained adapter
    try:
        pretrained_peft_config = PeftConfig.from_pretrained(cfg.model)
    except ValueError:
        pretrained_peft_config = None

    assert not (cfg.peft_init_kwargs and pretrained_peft_config), (
        f"peft_init_args is set but '{cfg.model}' is already a" " PEFT adapter."
    )

    base_model_path = (
        pretrained_peft_config.base_model_name_or_path  # type: ignore
        if pretrained_peft_config
        else cfg.model
    )
    assert base_model_path is not None

    model_kwargs.update(simple_parse_kwargs_string(cfg.model_kwargs))

    # Under FSDP each rank can read just its slice of a safetensors checkpoint
    reader = None
    if (
        cfg.fsdp
        and apply_fsdp
        and load_slices
        and not meta_init
        and dist.is_initialized()
        and dtype != "auto"
        and quantization_config is None
        and pretrained_peft_config is None
        and cfg.revision is None
    ):
        try:
            reader = ShardReader(
                base_model_path,
                dist.get_world_size(),
                dist.get_rank(),
                getattr(cfg, "seed", 0),
            )
        except FileNotFoundError:
            pass
    meta_init = meta_init or reader is not None

    if meta_init:
        config = AutoConfig.from_pretrained(
            base_model_path, revision=cfg.revision, **model_kwargs
        )
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(
                config,
                dtype=dtype,
                trust_remote_code=model_kwargs.get("trust_remote_code"),
            )
        # As from_pretrained leaves it; otherwise dropout is on
        model.eval()
        if reader is not None:
            reader.map_names(model)
    else:
        if quantization_config is None and stores_mxfp4_weights(
            base_model_path, revision=cfg.revision, **model_kwargs
        ):
            # On a GPU that can run its hub kernels transformers keeps gpt-oss
            # experts quantized, as buffers with no gradient. Dequantize them
            # to bf16 parameters, as it does on a CPU.
            quantization_config = Mxfp4Config(dequantize=True)
        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config
        # Hub kernels, which recent transformers enables whenever `kernels` is
        # installed, have no double backward, so MAGIC and Hessian-vector
        # products would silently drop e.g. GPT-2's GELU curvature.
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            device_map=device_map,
            dtype=dtype,
            revision=cfg.revision,
            **{"use_kernels": False, **model_kwargs},
        )
    apply_logit_scale(model, getattr(cfg, "logit_scale", 1.0))
    loss_reduction = getattr(cfg, "loss_reduction", "mean")
    model.loss_function = partial(weighted_causal_lm_ce, reduction=loss_reduction)

    # Before any PEFT wrapping, so the pattern matches the plain model's
    # module names.
    if cfg.moe_experts:
        expand_moe(model, cfg.moe_experts)

    target_modules = None

    if cfg.peft_init_kwargs:
        # Initialize a fresh PEFT adapter
        peft_kwargs = simple_parse_kwargs_string(cfg.peft_init_kwargs)
        peft_type = PeftType(peft_kwargs.pop("peft_type", "LORA"))
        default_lora_init = (
            peft_type == PeftType.LORA and "init_lora_weights" not in peft_kwargs
        )
        if meta_init and peft_type == PeftType.LORA:
            # Initialised per shard by shard_load.lora_init
            peft_kwargs["init_lora_weights"] = False
        peft_config_cls = PEFT_TYPE_TO_CONFIG_MAPPING[peft_type]
        model = get_peft_model(model, peft_config_cls(**peft_kwargs))
        if default_lora_init and not meta_init:
            # The weights a sharded load of this adapter starts from.
            seed = getattr(cfg, "seed", 0)
            with torch.no_grad():
                for path, param in model.named_parameters():
                    if ".lora_A." in path or ".lora_B." in path:
                        param.copy_(lora_init(path, param.shape, param.dtype, seed))
        target_modules = extract_peft_target_modules(model)
    elif pretrained_peft_config:
        # Load pretrained PEFT adapter
        model = PeftModel.from_pretrained(
            model,
            cfg.model,
            device_map=device_map,
            autocast_adapter_dtype=False,
        )
        target_modules = extract_peft_target_modules(model)  # type: ignore

    # Collectors start the backward pass at the first module they collect
    model.requires_grad_(False)

    # Apply FSDP if needed
    if cfg.fsdp and apply_fsdp:
        # On the device the model runs on, which need not be the accelerator
        # torch would pick
        device = torch.device(get_device(local_rank))
        if reader is not None and not reader.covers(model):
            # Some parameter is stored under another name, so load it whole
            reader.close()
            return setup_model_and_peft(
                cfg,
                device_map_auto,
                apply_fsdp,
                load_slices=False,
                **original_model_kwargs,
            )
        if reader is not None:
            materialize_buffers(model, model.config, device)
            reader.load_buffers(model)
            if batched_experts:
                store_experts_as_in_checkpoint(model, reader)

        mesh = None
        if dist.is_initialized():
            mesh = init_device_mesh(device.type, (dist.get_world_size(),))
        for layer in get_layer_list(model):  # type: ignore
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)

        if reader is not None:
            reader.fill(model, device)
            reader.close()

    if cfg.distributed.device_map_auto:
        check_on_gpus(model)
    return model, target_modules  # type: ignore


def estimate_advantage(ds: Dataset, cfg: DataConfig):
    """Group rollouts by prompt and estimate advantages."""
    df = ds.select_columns([cfg.prompt_column, cfg.reward_column]).to_pandas()
    df = assert_type(pd.DataFrame, df)

    advantages = df[cfg.reward_column] - df.groupby(cfg.prompt_column)[
        cfg.reward_column
    ].transform("mean")

    return advantages.tolist()


def filter_by_max_tokens(ds: Dataset, cfg: AttributionConfig) -> Dataset:
    """Filter the dataset by the max tokens limit. This is an experimental
    benchmarking feature that may be removed in the future.

    If the dataset has fewer tokens than ``max_tokens``, rows are
    repeated (tiled) until the budget is met so that benchmarks
    always process the requested number of tokens regardless of
    the on-disk dataset size.
    """
    if cfg.max_tokens is None:
        return ds

    lengths = ds["length"]
    dataset_tokens = sum(lengths)

    if dataset_tokens >= cfg.max_tokens:
        # Dataset is large enough: take a prefix.
        total_tokens = 0
        indices_to_keep: list[int] = []
        for idx, length in enumerate(lengths):
            if total_tokens + length > cfg.max_tokens:
                break
            indices_to_keep.append(idx)
            total_tokens += length

        if indices_to_keep:
            ds = ds.select(indices_to_keep)
            print(
                f"Filtered dataset to "
                f"{len(indices_to_keep)} examples "
                f"({total_tokens} tokens) "
                f"due to max_tokens limit."
            )
        else:
            print("Warning: No examples fit within " "max_tokens limit.")
    else:
        # Dataset is too small: tile rows to fill budget.
        n = len(ds)
        full_repeats = cfg.max_tokens // dataset_tokens
        indices = list(range(n)) * full_repeats
        total_tokens = dataset_tokens * full_repeats

        # Fill the remainder with a partial pass.
        for idx in range(n):
            if total_tokens + lengths[idx] > cfg.max_tokens:
                break
            indices.append(idx)
            total_tokens += lengths[idx]

        ds = ds.select(indices)
        print(
            f"Tiled dataset ~{full_repeats}x to "
            f"{len(indices)} examples "
            f"({total_tokens} tokens) "
            f"to reach max_tokens={cfg.max_tokens}."
        )

    return ds


def max_tokens_for_model(
    tokenizer, model_str: str, revision: str | None, trust_remote_code: bool = False
) -> int:
    # You might think model_max_length should always be the same as
    # max_position_embeddings, but some models (e.g. Pythia!) have a smaller
    # max_position_embeddings than model_max_length, so we need to check both.
    # Resolve the base model for config loading (PEFT adapters don't have
    # a full config.yaml, so we need the base model path).
    try:
        peft_cfg = PeftConfig.from_pretrained(model_str)
        if peft_cfg.base_model_name_or_path:
            model_str = peft_cfg.base_model_name_or_path
    except ValueError:
        pass

    model_cfg = AutoConfig.from_pretrained(
        model_str, revision=revision, trust_remote_code=trust_remote_code
    )
    model_max_length = getattr(tokenizer, "model_max_length", BIG_NUM)
    max_pos_emb = getattr(model_cfg, "max_position_embeddings", BIG_NUM)
    return min(model_max_length, max_pos_emb)


def setup_data_pipeline(
    cfg: AttributionConfig,
    data_cfg: DataConfig | None = None,
) -> tuple[Dataset, int]:
    """Handle data loading and preprocessing"""
    data_cfg = data_cfg or cfg.data

    ds = load_data_string(
        data_cfg.dataset, data_cfg.split, data_cfg.subset, data_cfg.data_kwargs
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer or cfg.model)
    trust_remote_code = bool(
        simple_parse_kwargs_string(cfg.model_kwargs).get("trust_remote_code", False)
    )
    max_model_length = max_tokens_for_model(
        tokenizer, cfg.model, cfg.revision, trust_remote_code
    )

    if data_cfg.chunk_length > 0:
        # Sanity check
        if data_cfg.chunk_length > max_model_length:
            raise ValueError(
                f"chunk_length {data_cfg.chunk_length} exceeds model's maximum context"
                f" length {max_model_length}"
            )

        tokenized = tokenize_and_chunk(
            ds,
            tokenizer,
            chunk_size=data_cfg.chunk_length,
        )
        return tokenized, len(ds)

    # The budget is per batch: above the context length a batch holds several
    # documents, each still cut to the context length
    max_token_bz = getattr(cfg, "token_batch_size", BIG_NUM)
    max_length = min(max_model_length, max_token_bz)
    remove_columns = set(ds.column_names) if cfg.drop_columns else set()
    tokenize_cfg = data_cfg

    if data_cfg.format_template:
        ds = apply_format(ds, data_cfg.format_template)
        tokenize_cfg = DataConfig(
            prompt_column="prompt" if "completion" in ds.column_names else "text",
            completion_column="completion" if "completion" in ds.column_names else "",
            truncation=data_cfg.truncation,
        )

    if not ds.column_names or "input_ids" not in ds.column_names:
        ds = ds.map(
            tokenize,
            batched=True,
            fn_kwargs=dict(
                args=tokenize_cfg,
                tokenizer=tokenizer,
                max_length=max_length,
            ),
        )

    # Pre-tokenized datasets may carry only `input_ids`, but batch allocation
    # needs a `length` column.
    if "length" not in ds.column_names:
        ds = ds.map(
            lambda batch: {"length": [len(ids) for ids in batch["input_ids"]]},
            batched=True,
        )

    # Suggest to the user that they turn on truncation
    if not data_cfg.truncation:
        max_doc_len = max(ds["length"])
        if max_model_length is not None and max_doc_len > max_model_length:
            warnings.warn(
                f"Dataset contains a document longer than the model can handle "
                f"({max_doc_len} > {max_model_length}). "
                f"Consider using --truncation."
            )
        elif max_doc_len > max_token_bz:
            warnings.warn(
                f"Dataset contains a document longer than token_batch_size "
                f"({max_doc_len} > {max_token_bz}). "
                f"Consider increasing --token_batch_size or using --truncation."
            )

    value_column = data_cfg.reward_column or data_cfg.advantage_column
    if value_column:
        assert isinstance(ds, Dataset), "Dataset required for advantage estimation"

        values = np.array(ds[value_column], dtype=np.float64)
        nan_mask = np.isnan(values)
        if nan_mask.any():
            if data_cfg.skip_nan_rewards:
                print(f"Warning: Filtering out {nan_mask.sum()} rows with NaN values")
                ds = ds.filter(lambda _, idx: not nan_mask[idx], with_indices=True)
            else:
                raise ValueError(f"Column '{value_column}' contains NaN values")

        if data_cfg.reward_column:
            advantages = estimate_advantage(ds, data_cfg)
        else:
            advantages = ds[data_cfg.advantage_column][:]
        if "advantage" in ds.column_names:
            ds = ds.remove_columns("advantage")
        ds = ds.add_column(
            "advantage",
            advantages,
            new_fingerprint="advantage",  # type: ignore
        )

    # Experimental benchmarking feature
    if cfg.max_tokens is not None:
        ds = filter_by_max_tokens(ds, cfg)

    # Remove extraneous columns
    keep = {"length", "input_ids", "labels"}
    if value_column:
        keep.add("advantage")
    if data_cfg.span_column:
        keep.add(data_cfg.span_column)
    remove_columns -= keep
    remove_columns &= set(ds.column_names)
    if remove_columns:
        ds = ds.remove_columns(list(remove_columns))

    return ds, len(ds)
