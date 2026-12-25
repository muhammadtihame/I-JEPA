"""Validated YAML configuration management for JEPA-Lite."""

from __future__ import annotations

import ast
import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

import yaml

VALID_ACCELERATORS = {"auto", "cpu", "cuda", "mps"}
VALID_PRECISIONS = {"fp32", "fp16", "bf16"}
VALID_DATASETS = {"synthetic", "cifar10", "cifar100", "imagefolder", "unlabeled", "stl10"}
VALID_POS_EMBED = {"sincos", "learned"}
VALID_MASK_STRATEGIES = {"multiblock", "random"}
VALID_OPTIMIZERS = {"adamw", "adam"}
VALID_SCHEDULERS = {"cosine", "constant"}
VALID_EMA_SCHEDULES = {"cosine", "constant"}
VALID_LOSSES = {"smooth_l1", "cosine", "mse"}
VALID_TARGET_NORMS = {"layer_norm", "l2", "none"}
VALID_POOLING = {"mean", "cls"}


class ConfigError(ValueError):
    """Raised when a configuration is invalid or contains unknown keys."""


@dataclass
class ProjectConfig:
    name: str = "jepa-lite"
    experiment_name: str = "experiment"
    seed: int = 42
    output_dir: str = "runs"
    deterministic: bool = False


@dataclass
class DeviceConfig:
    accelerator: str = "auto"
    precision: str = "fp32"


@dataclass
class DataConfig:
    dataset: str = "cifar10"
    root: str = "./data"
    download: bool = False
    image_size: int = 32
    channels: int = 3
    num_workers: int = 0
    pin_memory: bool = False
    validation_fraction: float = 0.1
    train_subset: int | None = None
    validation_subset: int | None = None
    test_subset: int | None = None
    synthetic_train_size: int = 64
    synthetic_val_size: int = 16
    synthetic_test_size: int = 32
    synthetic_num_classes: int = 4
    color_jitter: float = 0.0
    horizontal_flip: bool = True
    crop_scale_min: float = 0.8
    crop_scale_max: float = 1.0
    normalize_mean: list[float] | None = None
    normalize_std: list[float] | None = None


@dataclass
class ModelConfig:
    patch_size: int = 4
    embed_dim: int = 128
    depth: int = 4
    num_heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attention_dropout: float = 0.0
    drop_path: float = 0.0
    positional_embedding: str = "sincos"
    use_cls_token: bool = False
    pool: str = "mean"
    activation_checkpointing: bool = False
    layer_norm_eps: float = 1e-6
    qkv_bias: bool = True


@dataclass
class PredictorConfig:
    embed_dim: int = 64
    depth: int = 2
    num_heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attention_dropout: float = 0.0
    drop_path: float = 0.0
    sequential_blocks: bool = True
    qkv_bias: bool = True
    layer_norm_eps: float = 1e-6


@dataclass
class MaskingConfig:
    strategy: str = "multiblock"
    num_target_blocks: int = 2
    target_scale: list[float] = field(default_factory=lambda: [0.15, 0.20])
    target_aspect_ratio: list[float] = field(default_factory=lambda: [0.75, 1.50])
    context_scale: list[float] = field(default_factory=lambda: [0.85, 1.0])
    context_aspect_ratio: list[float] = field(default_factory=lambda: [0.75, 1.50])
    allow_target_overlap: bool = True
    min_context_tokens: int = 8
    min_target_tokens: int = 4
    max_attempts: int = 100
    random_mask_ratio: float = 0.5


@dataclass
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    gradient_clip_norm: float = 1.0
    log_interval: int = 10
    checkpoint_interval: int = 1
    keep_last_n_checkpoints: int = 2
    max_steps: int | None = None
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    early_stopping_patience: int | None = None
    validate_every_n_epochs: int = 1
    save_plots: bool = True
    save_mask_visualizations: bool = True
    nan_guard_max_incidents: int = 3
    nan_guard_lr_factor: float = 0.5


@dataclass
class OptimizerConfig:
    name: str = "adamw"
    learning_rate: float = 3e-4
    weight_decay: float = 0.04
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    eps: float = 1e-8


@dataclass
class SchedulerConfig:
    name: str = "cosine"
    warmup_epochs: float = 2.0
    min_learning_rate: float = 1e-6


@dataclass
class EMAConfig:
    schedule: str = "cosine"
    start: float = 0.996
    end: float = 1.0


@dataclass
class LossConfig:
    name: str = "smooth_l1"
    beta: float = 1.0
    target_normalization: str = "layer_norm"
    reduction_mode: Literal["block_mean", "token_mean"] = "block_mean"


@dataclass
class RegularizationConfig:
    variance_weight: float = 0.0
    covariance_weight: float = 0.0
    variance_target: float = 1.0


@dataclass
class ControllerConfig:
    """Collapse-Aware Adaptive Controller (CAAC) settings; disabled by default."""

    enabled: bool = False
    warmup_steps: int = 50
    eval_interval_steps: int = 25
    window_batches: int = 64
    max_window_samples: int = 1024
    min_window_samples: int = 128
    risk_smoothing: float = 0.5
    variance_floor: float = 0.01
    rank_ratio_floor: float = 0.10
    cosine_ceiling: float = 0.80
    watch_enter_risk: float = 0.35
    watch_exit_risk: float = 0.25
    intervene_enter_risk: float = 0.60
    intervene_exit_risk: float = 0.45
    watch_variance_weight: float = 0.5
    watch_covariance_weight: float = 0.05
    watch_ema_offset: float = -0.002
    intervene_variance_weight: float = 2.0
    intervene_covariance_weight: float = 0.2
    intervene_ema_offset: float = -0.005
    max_variance_weight: float = 5.0
    max_covariance_weight: float = 1.0
    max_ema_offset: float = 0.01


@dataclass
class EvaluationConfig:
    linear_probe: bool = True
    knn: bool = True
    knn_k: int = 20
    knn_temperature: float = 0.07
    collapse_diagnostics: bool = True
    collapse_num_samples: int = 4096
    collapse_variance_threshold: float = 1e-3
    collapse_effective_rank_ratio_threshold: float = 0.05
    collapse_cosine_threshold: float = 0.95
    linear_epochs: int = 20
    linear_batch_size: int = 64
    linear_lr: float = 1e-2
    linear_weight_decay: float = 0.0
    feature_batch_size: int = 64
    encoder_source: Literal["target", "context"] = "target"


@dataclass
class LoggingConfig:
    csv: bool = True
    jsonl: bool = True
    tensorboard: bool = False
    wandb: bool = False


@dataclass
class JEPAConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    regularization: RegularizationConfig = field(default_factory=RegularizationConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        """Write configuration snapshot to YAML."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
        return out

    def validate(self) -> None:
        """Validate all cross-field constraints and ranges."""
        if self.device.accelerator not in VALID_ACCELERATORS:
            raise ConfigError(
                f"device.accelerator must be one of {sorted(VALID_ACCELERATORS)}, "
                f"got {self.device.accelerator!r}"
            )
        if self.device.precision not in VALID_PRECISIONS:
            raise ConfigError(
                f"device.precision must be one of {sorted(VALID_PRECISIONS)}, "
                f"got {self.device.precision!r}"
            )
        if self.data.dataset not in VALID_DATASETS:
            raise ConfigError(
                f"data.dataset must be one of {sorted(VALID_DATASETS)}, got {self.data.dataset!r}"
            )
        if self.data.image_size <= 0:
            raise ConfigError("data.image_size must be positive")
        if self.data.channels <= 0:
            raise ConfigError("data.channels must be positive")
        if self.data.num_workers < 0:
            raise ConfigError("data.num_workers must be >= 0")
        if not (0.0 <= self.data.validation_fraction < 1.0):
            raise ConfigError("data.validation_fraction must be in [0.0, 1.0)")
        if not (0.0 < self.data.crop_scale_min <= self.data.crop_scale_max <= 1.0):
            raise ConfigError("data crop scales must satisfy 0 < min <= max <= 1")
        for name in ("train_subset", "validation_subset", "test_subset"):
            val = getattr(self.data, name)
            if val is not None and val <= 0:
                raise ConfigError(f"data.{name} must be positive or null, got {val}")

        if self.model.patch_size <= 0:
            raise ConfigError("model.patch_size must be positive")
        if self.data.image_size % self.model.patch_size != 0:
            raise ConfigError(
                f"data.image_size ({self.data.image_size}) must be divisible by "
                f"model.patch_size ({self.model.patch_size})"
            )
        if self.model.embed_dim <= 0 or self.model.embed_dim % self.model.num_heads != 0:
            raise ConfigError(
                f"model.embed_dim ({self.model.embed_dim}) must be positive and divisible by "
                f"model.num_heads ({self.model.num_heads})"
            )
        if self.model.depth <= 0:
            raise ConfigError("model.depth must be positive")
        if self.model.num_heads <= 0:
            raise ConfigError("model.num_heads must be positive")
        if self.model.positional_embedding not in VALID_POS_EMBED:
            raise ConfigError(
                f"model.positional_embedding must be one of {sorted(VALID_POS_EMBED)}"
            )
        if self.model.positional_embedding == "sincos" and self.model.embed_dim % 4 != 0:
            raise ConfigError(
                f"2D sincos positional embedding requires model.embed_dim ({self.model.embed_dim}) "
                "to be divisible by 4"
            )
        if self.model.pool not in VALID_POOLING:
            raise ConfigError(f"model.pool must be one of {sorted(VALID_POOLING)}")
        if self.model.pool == "cls" and not self.model.use_cls_token:
            raise ConfigError("model.pool='cls' requires model.use_cls_token=true")
        if not (0.0 <= self.model.dropout < 1.0):
            raise ConfigError("model.dropout must be in [0, 1)")
        if not (0.0 <= self.model.attention_dropout < 1.0):
            raise ConfigError("model.attention_dropout must be in [0, 1)")
        if not (0.0 <= self.model.drop_path < 1.0):
            raise ConfigError("model.drop_path must be in [0, 1)")

        if self.predictor.embed_dim <= 0:
            raise ConfigError("predictor.embed_dim must be positive")
        if self.predictor.embed_dim % self.predictor.num_heads != 0:
            raise ConfigError(
                f"predictor.embed_dim ({self.predictor.embed_dim}) must be divisible by "
                f"predictor.num_heads ({self.predictor.num_heads})"
            )
        if self.predictor.depth <= 0:
            raise ConfigError("predictor.depth must be positive")
        if self.predictor.num_heads <= 0:
            raise ConfigError("predictor.num_heads must be positive")

        if self.masking.strategy not in VALID_MASK_STRATEGIES:
            raise ConfigError(f"masking.strategy must be one of {sorted(VALID_MASK_STRATEGIES)}")
        if self.masking.num_target_blocks <= 0:
            raise ConfigError("masking.num_target_blocks must be positive")
        for field_name in ("target_scale", "context_scale"):
            bounds = getattr(self.masking, field_name)
            if len(bounds) != 2 or not (0.0 < bounds[0] <= bounds[1] <= 1.0):
                raise ConfigError(
                    f"masking.{field_name} must be [min, max] with 0 < min <= max <= 1, got {bounds}"
                )
        for field_name in ("target_aspect_ratio", "context_aspect_ratio"):
            bounds = getattr(self.masking, field_name)
            if len(bounds) != 2 or not (0.0 < bounds[0] <= bounds[1]):
                raise ConfigError(
                    f"masking.{field_name} must be [min, max] with 0 < min <= max, got {bounds}"
                )
        if self.masking.min_context_tokens <= 0:
            raise ConfigError("masking.min_context_tokens must be positive")
        if self.masking.min_target_tokens <= 0:
            raise ConfigError("masking.min_target_tokens must be positive")
        if self.masking.max_attempts <= 0:
            raise ConfigError("masking.max_attempts must be positive")
        if not (0.0 < self.masking.random_mask_ratio < 1.0):
            raise ConfigError("masking.random_mask_ratio must be in (0, 1)")

        num_patches = (self.data.image_size // self.model.patch_size) ** 2
        if self.masking.min_context_tokens + self.masking.min_target_tokens > num_patches:
            raise ConfigError(
                f"Impossible masking constraints: min_context_tokens "
                f"({self.masking.min_context_tokens}) + min_target_tokens "
                f"({self.masking.min_target_tokens}) > total patches ({num_patches})"
            )

        if self.training.epochs <= 0:
            raise ConfigError("training.epochs must be positive")
        if self.training.batch_size <= 0:
            raise ConfigError("training.batch_size must be positive")
        if self.training.gradient_accumulation_steps <= 0:
            raise ConfigError("training.gradient_accumulation_steps must be positive")
        if self.training.gradient_clip_norm < 0:
            raise ConfigError("training.gradient_clip_norm must be >= 0")
        if self.training.checkpoint_interval <= 0:
            raise ConfigError("training.checkpoint_interval must be positive")
        if self.training.keep_last_n_checkpoints < 0:
            raise ConfigError("training.keep_last_n_checkpoints must be >= 0")
        if self.training.validate_every_n_epochs <= 0:
            raise ConfigError("training.validate_every_n_epochs must be positive")

        if self.optimizer.name not in VALID_OPTIMIZERS:
            raise ConfigError(f"optimizer.name must be one of {sorted(VALID_OPTIMIZERS)}")
        if self.optimizer.learning_rate <= 0:
            raise ConfigError("optimizer.learning_rate must be positive")
        if self.optimizer.weight_decay < 0:
            raise ConfigError("optimizer.weight_decay must be >= 0")
        if len(self.optimizer.betas) != 2 or not all(0.0 <= b < 1.0 for b in self.optimizer.betas):
            raise ConfigError("optimizer.betas must contain two values in [0, 1)")

        if self.scheduler.name not in VALID_SCHEDULERS:
            raise ConfigError(f"scheduler.name must be one of {sorted(VALID_SCHEDULERS)}")
        if self.scheduler.warmup_epochs < 0:
            raise ConfigError("scheduler.warmup_epochs must be >= 0")
        if self.scheduler.min_learning_rate < 0:
            raise ConfigError("scheduler.min_learning_rate must be >= 0")

        if self.ema.schedule not in VALID_EMA_SCHEDULES:
            raise ConfigError(f"ema.schedule must be one of {sorted(VALID_EMA_SCHEDULES)}")
        if not (0.0 <= self.ema.start <= 1.0) or not (0.0 <= self.ema.end <= 1.0):
            raise ConfigError("ema.start and ema.end must be in [0, 1]")

        if self.loss.name not in VALID_LOSSES:
            raise ConfigError(f"loss.name must be one of {sorted(VALID_LOSSES)}")
        if self.loss.beta <= 0:
            raise ConfigError("loss.beta must be positive")
        if self.loss.target_normalization not in VALID_TARGET_NORMS:
            raise ConfigError(
                f"loss.target_normalization must be one of {sorted(VALID_TARGET_NORMS)}"
            )
        if self.loss.reduction_mode not in {"block_mean", "token_mean"}:
            raise ConfigError("loss.reduction_mode must be 'block_mean' or 'token_mean'")

        if self.regularization.variance_weight < 0 or self.regularization.covariance_weight < 0:
            raise ConfigError("regularization weights must be >= 0")
        if self.training.nan_guard_max_incidents < 0:
            raise ConfigError("training.nan_guard_max_incidents must be >= 0")
        if not (0.0 < self.training.nan_guard_lr_factor <= 1.0):
            raise ConfigError("training.nan_guard_lr_factor must be in (0, 1]")
        ctl = self.controller
        if ctl.warmup_steps < 0 or ctl.eval_interval_steps <= 0:
            raise ConfigError("controller warmup_steps >= 0 and eval_interval_steps > 0 required")
        if ctl.window_batches <= 0 or ctl.max_window_samples <= 0 or ctl.min_window_samples <= 0:
            raise ConfigError("controller window sizes must be positive")
        if ctl.min_window_samples > ctl.max_window_samples:
            raise ConfigError("controller.min_window_samples must be <= max_window_samples")
        if not (0.0 <= ctl.risk_smoothing < 1.0):
            raise ConfigError("controller.risk_smoothing must be in [0, 1)")
        if ctl.variance_floor <= 0 or ctl.rank_ratio_floor <= 0:
            raise ConfigError("controller variance/rank floors must be positive")
        if not (-1.0 <= ctl.cosine_ceiling < 1.0):
            raise ConfigError("controller.cosine_ceiling must be in [-1, 1)")
        if not (0.0 <= ctl.watch_exit_risk < ctl.watch_enter_risk <= 1.0):
            raise ConfigError("controller watch exit risk must be < watch enter risk")
        if not (0.0 <= ctl.intervene_exit_risk < ctl.intervene_enter_risk <= 1.0):
            raise ConfigError("controller intervene exit risk must be < intervene enter risk")
        if ctl.watch_enter_risk >= ctl.intervene_enter_risk:
            raise ConfigError("controller watch enter risk must be < intervene enter risk")
        for name in (
            "watch_variance_weight",
            "watch_covariance_weight",
            "intervene_variance_weight",
            "intervene_covariance_weight",
            "max_variance_weight",
            "max_covariance_weight",
            "max_ema_offset",
        ):
            if getattr(ctl, name) < 0:
                raise ConfigError(f"controller.{name} must be >= 0")
        if self.evaluation.knn_k <= 0:
            raise ConfigError("evaluation.knn_k must be positive")
        if self.evaluation.knn_temperature <= 0:
            raise ConfigError("evaluation.knn_temperature must be positive")
        if self.evaluation.encoder_source not in {"target", "context"}:
            raise ConfigError("evaluation.encoder_source must be 'target' or 'context'")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_yaml_with_inheritance(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    if seen is None:
        seen = set()
    if resolved in seen:
        raise ConfigError(f"Circular config inheritance detected at {resolved}")
    seen.add(resolved)

    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config root must be a mapping in {resolved}")

    inherits = raw.pop("inherits", None)
    if inherits is None:
        return raw

    parents = [inherits] if isinstance(inherits, str) else list(inherits)
    merged: dict[str, Any] = {}
    for parent in parents:
        parent_path = (resolved.parent / parent).resolve()
        merged = _deep_merge(merged, _load_yaml_with_inheritance(parent_path, seen.copy()))
    return _deep_merge(merged, raw)


def _coerce_value(value: Any, target_type: Any, path: str) -> Any:
    """Coerce a raw value into a target annotated type."""
    origin = get_origin(target_type)
    args = get_args(target_type)

    if origin is None:
        if target_type is bool:
            if isinstance(value, bool):
                return value
            raise ConfigError(f"Expected boolean for {path}, got {value!r}")
        if target_type is int:
            if isinstance(value, bool):
                raise ConfigError(f"Expected integer for {path}, got bool {value!r}")
            return int(value)
        if target_type is float:
            if isinstance(value, bool):
                raise ConfigError(f"Expected float for {path}, got bool {value!r}")
            return float(value)
        if target_type is str:
            return str(value)
        if target_type is Any:
            return value
        return value

    # Handle Optional / Union (including X | None)
    if origin is type(None):
        return None
    if origin in (list,):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"Expected list for {path}, got {value!r}")
        elem_type = args[0] if args else Any
        return [_coerce_value(v, elem_type, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is Literal:
        if value not in args:
            raise ConfigError(f"Expected one of {args} for {path}, got {value!r}")
        return value
    # UnionType (Python 3.10+ X | Y) or typing.Union
    if str(origin) in ("typing.Union", "<class 'types.UnionType'>") or origin is type(int | None):
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        last_err: Exception | None = None
        for candidate in non_none:
            try:
                return _coerce_value(value, candidate, path)
            except (ConfigError, ValueError, TypeError) as exc:
                last_err = exc
        raise ConfigError(f"Could not coerce {value!r} for {path}: {last_err}")

    return value


def _build_dataclass(cls: type[Any], data: dict[str, Any], prefix: str = "") -> Any:
    """Instantiate a dataclass strictly, rejecting unknown keys."""
    if not isinstance(data, dict):
        raise ConfigError(
            f"Expected mapping for {prefix or cls.__name__}, got {type(data).__name__}"
        )
    allowed_fields = {f.name: f for f in fields(cls)}
    unknown = set(data.keys()) - set(allowed_fields.keys())
    if unknown:
        location = f" in '{prefix}'" if prefix else ""
        raise ConfigError(f"Unknown configuration key(s){location}: {sorted(unknown)}")

    type_hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name in allowed_fields:
        if name not in data:
            continue
        raw_val = data[name]
        full_path = f"{prefix}.{name}" if prefix else name
        hint = type_hints.get(name, Any)
        if isinstance(hint, type) and is_dataclass(hint) and isinstance(raw_val, dict):
            kwargs[name] = _build_dataclass(hint, raw_val, full_path)
        else:
            kwargs[name] = _coerce_value(raw_val, hint, full_path)
    return cls(**kwargs)


def parse_override_value(raw: str) -> Any:
    """Parse a CLI override value string into a Python primitive."""
    low = raw.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def apply_overrides(data: dict[str, Any], overrides: list[str] | dict[str, Any]) -> dict[str, Any]:
    """Apply dotted key=value overrides to a configuration mapping."""
    result = copy.deepcopy(data)
    items: list[tuple[str, Any]] = []
    if isinstance(overrides, dict):
        items = list(overrides.items())
    else:
        for entry in overrides:
            if "=" not in entry:
                raise ConfigError(f"Override must use key=value syntax, got {entry!r}")
            k, v = entry.split("=", 1)
            items.append((k.strip(), parse_override_value(v)))

    for dotted_key, value in items:
        parts = dotted_key.split(".")
        cursor = result
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return result


def config_from_dict(data: dict[str, Any]) -> JEPAConfig:
    """Construct and validate a JEPAConfig from a dictionary."""
    cfg: JEPAConfig = _build_dataclass(JEPAConfig, data)
    cfg.validate()
    return cfg


def load_config(
    path: str | Path,
    overrides: list[str] | dict[str, Any] | None = None,
) -> JEPAConfig:
    """Load a YAML config (with inheritance), apply optional overrides, and validate."""
    data = _load_yaml_with_inheritance(Path(path))
    if overrides:
        data = apply_overrides(data, overrides)
    return config_from_dict(data)
