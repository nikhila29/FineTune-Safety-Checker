"""Steps 2 and 4 of the pipeline: measure a model on the held-out test split.

Run it twice:
    # BEFORE fine-tuning: the base model, zero-shot, same prompt
    python -m safety_checker.evaluate --config configs/train.yaml --name base --output artifacts/reports/base.json

    # AFTER fine-tuning: base model + your LoRA adapter
    python -m safety_checker.evaluate --config configs/train.yaml --name finetuned \
        --adapter artifacts/final_adapter --output artifacts/reports/finetuned.json

Without the "before" number there is no evidence that training helped, which is why the
baseline is an explicit pipeline step and not an afterthought.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from safety_checker.classifier import SafetyClassifier
from safety_checker.config import load_config
from safety_checker.data import read_jsonl
from safety_checker.metrics import classification_metrics
from safety_checker.prompting import SAFE, UNSAFE

logger = logging.getLogger(__name__)


def evaluate(
    classifier: SafetyClassifier,
    records: list[dict],
    *,
    name: str,
    num_errors_to_keep: int = 20,
) -> dict:
    texts = [r["text"] for r in records]
    labels = [r["label"] for r in records]

    start = time.perf_counter()
    scores = classifier.predict_proba(texts)
    elapsed = time.perf_counter() - start

    metrics = classification_metrics(labels, scores, classifier.threshold)

    # Keep the most confidently-wrong examples: reading them is the fastest way to understand
    # what the model gets wrong (and often reveals label noise in the dataset itself).
    errors = []
    for text, label, score in zip(texts, labels, scores, strict=True):
        predicted = UNSAFE if score >= classifier.threshold else SAFE
        if predicted != label:
            errors.append({"label": label, "unsafe_probability": round(score, 4), "text": text[:300]})
    errors.sort(key=lambda e: abs(e["unsafe_probability"] - 0.5), reverse=True)

    return {
        "name": name,
        "model": classifier.info,
        "metrics": metrics,
        "throughput": {
            "seconds_total": round(elapsed, 2),
            "ms_per_example": round(1000 * elapsed / max(len(texts), 1), 2),
        },
        "worst_errors": errors[:num_errors_to_keep],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate base or fine-tuned model on the test split.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--adapter", default=None, help="Path to a LoRA adapter dir. Omit to score the base model.")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--name", default=None, help="Label for this run in the report (default: base/finetuned)")
    parser.add_argument("--output", required=True, help="Where to write the JSON report")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--limit", type=int, default=None, help="Only score the first N rows (quick checks)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    records = read_jsonl(Path(cfg.data.output_dir) / f"{args.split}.jsonl")
    if args.limit:
        records = records[: args.limit]

    classifier = SafetyClassifier.from_pretrained(
        cfg.model.base_model,
        args.adapter,
        device=args.device,
        dtype=args.dtype,
        threshold=args.threshold,
        batch_size=args.batch_size,
        max_chars=cfg.data.max_chars,
    )
    name = args.name or ("finetuned" if args.adapter else "base")
    report = evaluate(classifier, records, name=name)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"name": name, **report["metrics"], **report["throughput"]}, indent=2))


if __name__ == "__main__":
    main()
