"""Hardware detection and model loading shared by evaluation, the CLI and the API.

The same code has to run on three very different machines:
    * Kaggle / Colab: NVIDIA T4 GPU (CUDA, fp16 only: the T4 has no fast bfloat16)
    * your Mac:       Apple Silicon GPU (MPS backend)
    * Docker / CI:    plain CPU
so device and precision are picked automatically, but can always be forced from config/env.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def pick_device(preferred: str = "auto") -> str:
    """'auto' -> cuda if available, else Apple mps, else cpu."""
    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cuda_supports_bf16() -> bool:
    # Ampere (compute capability 8.x) and newer have native bfloat16. The T4 is 7.5.
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8


def pick_dtype(device: str, preferred: str = "auto") -> torch.dtype:
    """Precision used to hold the model weights for inference.

    16-bit halves memory vs float32 (1.5B params: ~3 GB instead of ~6 GB), which is what lets the
    model run on an 8 GB laptop. bfloat16 is preferred where available because it has the same
    numeric range as float32 (no overflow -> no NaNs); float16 is used on GPUs without bf16.
    """
    if preferred != "auto":
        if preferred not in _DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_DTYPES)} or 'auto', got {preferred!r}")
        return _DTYPES[preferred]
    if device == "cuda":
        return torch.bfloat16 if cuda_supports_bf16() else torch.float16
    # Apple Silicon and modern CPUs handle bfloat16 well enough for inference.
    return torch.bfloat16


def load_tokenizer(base_model: str) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:  # Qwen defines one, other model families may not
        tokenizer.pad_token = tokenizer.eos_token
    # LEFT padding for batched inference: every sequence then ends at the last position, so
    # `logits[:, -1]` is the next-token prediction for every row of the batch.
    tokenizer.padding_side = "left"
    # If a prompt is ever too long, drop tokens from the start rather than cutting off the
    # end of the chat template (which is where the model is asked to answer).
    tokenizer.truncation_side = "left"
    return tokenizer


def load_model_for_inference(
    base_model: str,
    adapter_path: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
    merge_adapter: bool = True,
) -> tuple[Any, Any, dict[str, str]]:
    """Load base model (+ optional LoRA adapter) ready for inference.

    Returns (model, tokenizer, info) where `info` describes what was loaded (exposed by the API).
    """
    from transformers import AutoModelForCausalLM

    device = pick_device(device)
    torch_dtype = pick_dtype(device, dtype)
    logger.info("Loading %s on %s (%s)", base_model, device, torch_dtype)

    tokenizer = load_tokenizer(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch_dtype)

    if adapter_path:
        from peft import PeftModel

        logger.info("Attaching LoRA adapter from %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)
        if merge_adapter:
            # Fold the low-rank update into the base weights (W' = W + B@A * alpha/r).
            # Same outputs, but no extra adapter matmuls per layer -> faster inference.
            model = model.merge_and_unload()

    model.to(device)
    model.eval()
    info = {
        "base_model": base_model,
        "adapter": adapter_path or "none",
        "device": device,
        "dtype": str(torch_dtype).replace("torch.", ""),
    }
    return model, tokenizer, info
