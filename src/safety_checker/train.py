"""Step 3 of the pipeline: QLoRA supervised fine-tuning with Hugging Face TRL.

    python -m safety_checker.train --config configs/train.yaml

WHAT HAPPENS, IN ORDER
----------------------
1. Load train/validation JSONL produced by data.py (prompt-completion chat format).
2. Load the base model. With `quantization: 4bit` (QLoRA), its weights are stored in 4-bit NF4
   via bitsandbytes: ~1 GB instead of ~3 GB, and they stay FROZEN.
3. Attach LoRA adapters: small trainable matrices A (r x d) and B (d x r) next to each attention and
   MLP projection. Only these are trained, about 1% of the parameters.
4. SFTTrainer runs the training loop. Because the data is prompt-completion, the loss is computed
   ONLY on the answer token ("safe"/"unsafe"), not on the long system prompt.
5. Evaluate on the validation split every `eval_steps`, keep the best checkpoint (lowest eval loss).
6. Save the adapter (~74 MB for r=16 on Qwen2.5-1.5B) + tokenizer + the exact config used,
   into `<output_dir>/final_adapter`.

The adapter is the deliverable: at serving time it is loaded on top of the original base model.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from safety_checker.config import ExperimentConfig, load_config
from safety_checker.modeling import cuda_supports_bf16

logger = logging.getLogger(__name__)


def resolve_precision(requested: str) -> tuple[bool, bool, torch.dtype]:
    """Returns (bf16, fp16, model_dtype) for the Trainer.

    * Ampere+ GPU (A100, L4, ...)  -> bf16 mixed precision
    * T4 (Kaggle/Colab free tier)   -> fp16 mixed precision (T4 has no native bf16)
    * CPU / Apple MPS               -> plain fp32 (mixed precision there is slow or unsupported)
    """
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "bf16" if cuda_supports_bf16() else "fp16"
        else:
            requested = "fp32"
    table = {
        "bf16": (True, False, torch.bfloat16),
        "fp16": (False, True, torch.float16),
        "fp32": (False, False, torch.float32),
    }
    if requested not in table:
        raise ValueError(f"precision must be auto|bf16|fp16|fp32, got {requested!r}")
    return table[requested]


def build_quantization_config(cfg: ExperimentConfig, compute_dtype: torch.dtype) -> Any:
    if cfg.model.quantization == "none":
        return None
    if cfg.model.quantization != "4bit":
        raise ValueError("model.quantization must be '4bit' or 'none'")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "4-bit QLoRA needs an NVIDIA GPU (bitsandbytes). Run on Kaggle/Colab, or set "
            "`model.quantization: none` (see configs/smoke.yaml) to train plain LoRA on CPU/MPS."
        )
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",  # NormalFloat4: the QLoRA paper's data type for normally-distributed weights
        bnb_4bit_use_double_quant=True,  # also quantize the quantization constants (~0.4 bit/param saved)
        bnb_4bit_compute_dtype=compute_dtype,  # weights are de-quantized to this dtype for each matmul
    )


def train(cfg: ExperimentConfig) -> dict[str, Any]:
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    t = cfg.training
    data_dir = Path(cfg.data.output_dir)
    files = {"train": str(data_dir / "train.jsonl"), "validation": str(data_dir / "validation.jsonl")}
    ds = load_dataset("json", data_files=files)
    # Keep only the two columns TRL needs; `text`/`label` are for evaluation.
    ds = ds.select_columns(["prompt", "completion"])
    logger.info("Train rows: %d | validation rows: %d", len(ds["train"]), len(ds["validation"]))

    bf16, fp16, model_dtype = resolve_precision(t.precision)
    quant_config = build_quantization_config(cfg, model_dtype)

    # Tokenizer for TRAINING uses the default right padding (left padding is only for inference).
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model_init_kwargs: dict[str, Any] = {"dtype": model_dtype}
    if torch.cuda.is_available():
        model_init_kwargs["device_map"] = {"": 0}  # whole model on GPU 0 (Kaggle gives 2 T4s; we use one)

    args = SFTConfig(
        output_dir=t.output_dir,
        num_train_epochs=t.num_train_epochs,
        max_steps=t.max_steps,
        per_device_train_batch_size=t.per_device_train_batch_size,
        per_device_eval_batch_size=t.per_device_eval_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler_type,
        warmup_steps=t.warmup_ratio,  # TRL >= 1.x: a float in [0, 1) is read as a ratio of total steps
        weight_decay=t.weight_decay,
        max_grad_norm=t.max_grad_norm,
        max_length=t.max_length,
        completion_only_loss=True,  # loss on the answer only (explicit, though it's TRL's default here)
        logging_steps=t.logging_steps,
        eval_strategy="steps",
        eval_steps=t.eval_steps,
        save_strategy="steps",
        save_steps=t.save_steps,
        save_total_limit=t.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        gradient_checkpointing=t.gradient_checkpointing,
        bf16=bf16,
        fp16=fp16,
        seed=t.seed,
        report_to="none",  # no Weights & Biases account needed
        model_init_kwargs=model_init_kwargs,
    )

    trainer = SFTTrainer(
        model=cfg.model.base_model,  # passing the name lets TRL load it with model_init_kwargs
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=tokenizer,
        peft_config=lora,
        quantization_config=quant_config,
    )

    if quant_config is not None and fp16:
        # TRL stores QLoRA adapter weights in bfloat16 (QLoRA paper default for Ampere GPUs).
        # fp16 mixed precision on a T4 expects fp32 master weights for the trainable params,
        # so we upcast the (tiny) adapter back to float32. The frozen 4-bit base is untouched.
        for param in trainer.model.parameters():
            if param.requires_grad:
                param.data = param.data.float()

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    logger.info("Trainable params: %s / %s (%.2f%%)", f"{trainable:,}", f"{total:,}", 100 * trainable / total)

    start = time.time()
    train_result = trainer.train()
    runtime = time.time() - start

    # Save FIRST (the best checkpoint is already loaded), so nothing after this point can lose
    # an hour of GPU training if it crashes.
    final_dir = Path(t.output_dir) / "final_adapter"
    trainer.save_model(str(final_dir))  # for a PEFT model this writes ONLY the adapter weights
    tokenizer.save_pretrained(str(final_dir))
    (final_dir / "experiment_config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    logger.info("Saved adapter to %s", final_dir)

    eval_metrics = trainer.evaluate()

    import peft
    import transformers
    import trl

    summary = {
        "base_model": cfg.model.base_model,
        "quantization": cfg.model.quantization,
        "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
        "train_rows": len(ds["train"]),
        "validation_rows": len(ds["validation"]),
        "trainable_params": trainable,
        "total_params": total,
        "train_loss": train_result.training_loss,
        "eval_loss": eval_metrics.get("eval_loss"),
        "runtime_seconds": round(runtime, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": trl.__version__,
        },
    }
    (final_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tune a small LLM as a prompt-safety classifier.")
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = train(load_config(args.config))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
