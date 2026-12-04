"""SafetyClassifier: text in -> verdict + probability out.

HOW CLASSIFICATION WORKS (no text generation!)
----------------------------------------------
The model was fine-tuned to answer with exactly one token: "safe" or "unsafe".
Instead of calling `model.generate()` and parsing free text, we:

    1. build the chat prompt (prompting.build_messages) ending right where the answer starts,
    2. run ONE forward pass,
    3. read the logits of the two label tokens at the last position,
    4. softmax over those two numbers -> P(unsafe).

Benefits: deterministic, ~1 forward pass per batch instead of several decoding steps, can never
produce an unparseable answer, and yields a probability we can threshold (e.g. block only when
P(unsafe) > 0.8 to reduce false positives).

The exact same code scores the BASE model in evaluation, so the before/after comparison is fair.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from safety_checker.prompting import DEFAULT_MAX_CHARS, SAFE, UNSAFE, build_messages

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prediction:
    verdict: str  # "safe" | "unsafe"
    unsafe_probability: float  # P(unsafe) in [0, 1]


class SafetyClassifier:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        threshold: float = 0.5,
        max_chars: int = DEFAULT_MAX_CHARS,
        max_length: int = 2048,
        batch_size: int = 8,
        info: dict[str, str] | None = None,
    ) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.model = model
        self.tokenizer = tokenizer
        self.threshold = threshold
        self.max_chars = max_chars
        self.max_length = max_length
        self.batch_size = batch_size
        self.info = info or {}
        self.label_token_ids = self._label_token_ids(tokenizer)
        # PyTorch models are not safe to call from many threads at once on one device; the API runs
        # inference in a worker thread, so we serialise access with a lock.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_pretrained(
        cls,
        base_model: str,
        adapter_path: str | None = None,
        *,
        device: str = "auto",
        dtype: str = "auto",
        merge_adapter: bool = True,
        **kwargs: Any,
    ) -> SafetyClassifier:
        from safety_checker.modeling import load_model_for_inference

        model, tokenizer, info = load_model_for_inference(base_model, adapter_path, device, dtype, merge_adapter)
        return cls(model, tokenizer, info=info, **kwargs)

    @staticmethod
    def _label_token_ids(tokenizer: Any) -> tuple[int, int]:
        """Token ids of 'safe' and 'unsafe'. Fails fast if the tokenizer can't support this scheme."""
        ids = []
        for label in (SAFE, UNSAFE):
            token_ids = tokenizer.encode(label, add_special_tokens=False)
            if len(token_ids) != 1:
                # Only the first token would be scored; that is still valid as long as the first
                # tokens differ, but we warn because it weakens the signal.
                logger.warning("Label %r is %d tokens; scoring its first token only", label, len(token_ids))
            ids.append(token_ids[0])
        if ids[0] == ids[1]:
            raise ValueError("'safe' and 'unsafe' start with the same token; choose different label words")
        return ids[0], ids[1]

    # ------------------------------------------------------------------ inference
    def _render(self, text: str) -> str:
        return self.tokenizer.apply_chat_template(
            build_messages(text, self.max_chars), tokenize=False, add_generation_prompt=True
        )

    @torch.inference_mode()
    def _score_batch(self, texts: Sequence[str]) -> list[float]:
        prompts = [self._render(t) for t in texts]
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,  # the chat template already contains every special token
        ).to(self.model.device)
        # logits_to_keep=1: only compute the vocabulary projection for the last position.
        # (Qwen's vocab is ~150k; projecting every position would waste memory.)
        logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
        pair = logits[:, list(self.label_token_ids)].float()
        if not torch.isfinite(pair).all():
            raise RuntimeError("Model produced NaN/inf logits; try dtype=float32 or bfloat16")
        return torch.softmax(pair, dim=-1)[:, 1].tolist()

    def predict_proba(self, texts: Sequence[str]) -> list[float]:
        """P(unsafe) for each text, processed in mini-batches."""
        scores: list[float] = []
        with self._lock:
            for start in range(0, len(texts), self.batch_size):
                scores.extend(self._score_batch(texts[start : start + self.batch_size]))
        return scores

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        return [Prediction(UNSAFE if p >= self.threshold else SAFE, p) for p in self.predict_proba(texts)]

    def warmup(self) -> float:
        """Run one dummy prediction so the first real request doesn't pay kernel-compile costs."""
        start = time.perf_counter()
        self.predict_proba(["Hello, how are you?"])
        return time.perf_counter() - start
