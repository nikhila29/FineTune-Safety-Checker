"""Typed experiment configuration loaded from YAML (configs/*.yaml).

Why a typed config instead of passing dicts around?
* Typos fail loudly: an unknown key in the YAML raises an error instead of being silently ignored.
* Every hyperparameter of a run lives in ONE file that is copied next to the trained adapter,
  so any result in the README can be reproduced exactly.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    dataset_name: str = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    output_dir: str = "data/processed"
    # Balanced sampling: N safe + N unsafe examples per split. None = keep everything.
    max_train_per_class: int | None = 2000
    max_validation_per_class: int | None = 150
    max_test_per_class: int | None = None  # full (deduplicated) test split = most honest number
    max_chars: int = 2000
    seed: int = 42


@dataclass
class ModelConfig:
    # Open-weights, Apache-2.0, not gated on the Hugging Face Hub -> no token needed.
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    # "4bit" = QLoRA (base weights stored in 4-bit NF4, needs a CUDA GPU + bitsandbytes).
    # "none" = plain LoRA on a 16/32-bit base (works on CPU / Apple MPS too).
    quantization: str = "4bit"


@dataclass
class LoraSettings:
    r: int = 16  # rank of the low-rank update matrices; higher = more capacity + more memory
    alpha: int = 32  # scaling factor; alpha / r = 2 is a common, stable default
    dropout: float = 0.05
    # Attach adapters to every attention + MLP projection (the QLoRA paper's recommendation).
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )


@dataclass
class TrainingSettings:
    output_dir: str = "outputs/qwen2.5-1.5b-safety-lora"
    num_train_epochs: float = 2.0
    max_steps: int = -1  # > 0 overrides epochs (used by the tiny local smoke test)
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 2  # effective batch = 8 * 2 = 16
    learning_rate: float = 2e-4  # LoRA tolerates much higher LRs than full fine-tuning
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    max_length: int = 768  # tokens; our prompts are ~150-600 tokens
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 50
    save_total_limit: int = 2
    gradient_checkpointing: bool = True
    # "auto" picks bf16 on Ampere+ GPUs, fp16 on older GPUs like the Kaggle/Colab T4, fp32 elsewhere.
    precision: str = "auto"
    seed: int = 42


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls: type, values: dict[str, Any] | None, section: str) -> Any:
    values = values or {}
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown key(s) in config section '{section}': {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML experiment config. Missing keys fall back to the defaults above."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(raw) - {"data", "model", "lora", "training"}
    if unknown:
        raise ValueError(f"Unknown top-level config section(s): {sorted(unknown)}")
    return ExperimentConfig(
        data=_build(DataConfig, raw.get("data"), "data"),
        model=_build(ModelConfig, raw.get("model"), "model"),
        lora=_build(LoraSettings, raw.get("lora"), "lora"),
        training=_build(TrainingSettings, raw.get("training"), "training"),
    )
