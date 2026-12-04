"""Step 1 of the pipeline: turn the raw Aegis 2.0 dataset into clean, balanced training files.

    python -m safety_checker.data --config configs/train.yaml

Output (in `data.output_dir`):
    train.jsonl / validation.jsonl / test.jsonl   one example per line
    stats.json                                     how many rows each cleaning step removed

THE DATASET
-----------
nvidia/Aegis-AI-Content-Safety-Dataset-2.0 (CC-BY-4.0, ~33k rows) contains real human prompts
sent to an LLM, each labelled `prompt_label` = "safe" | "unsafe" by human annotators. We only
classify the PROMPT (not the model response), so we use the `prompt` + `prompt_label` columns.

CLEANING STEPS (each one fixes a real problem in the raw data)
---------------------------------------------------------------
1. Drop "REDACTED" prompts: some prompts (from a suicide-detection source) are withheld in the
   public release and only the placeholder text "REDACTED" remains. Training on it would teach
   the model that the literal word "REDACTED" carries a label.
2. Deduplicate: the same prompt appears several times (once per model response). Duplicates
   over-weight some prompts and, worse, can leak between train and test.
3. Drop conflicting labels: if one prompt text is labelled both safe and unsafe, it is ambiguous;
   we remove it rather than guess.
4. Remove leakage: any prompt that appears in the test split is removed from train/validation, so
   the test score measures generalisation, not memorisation.
5. Balance: sample the same number of safe and unsafe examples for train/validation so the model
   cannot score well by always predicting the majority class. The test split is kept at its
   natural distribution by default (that is what the model will see in real life).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from safety_checker.config import DataConfig, load_config
from safety_checker.prompting import LABELS, build_completion, build_messages

logger = logging.getLogger(__name__)

SPLITS = ("train", "validation", "test")
_WS = re.compile(r"\s+")


def normalize_key(text: str) -> str:
    """Key used for deduplication: lowercase + collapsed whitespace (so 'Hi  there' == 'hi there')."""
    return _WS.sub(" ", text).strip().lower()


def clean_split(rows: Iterable[dict[str, Any]], stats: Counter, split: str) -> dict[str, tuple[str, str]]:
    """Apply cleaning steps 1-3 to one split.

    Returns {dedup_key: (text, label)}.
    """
    kept: dict[str, tuple[str, str]] = {}
    conflicting: set[str] = set()
    for row in rows:
        stats[f"{split}/raw"] += 1
        text = (row.get("prompt") or "").strip()
        label = (row.get("prompt_label") or "").strip().lower()

        if not text or text.upper() == "REDACTED":
            stats[f"{split}/dropped_redacted_or_empty"] += 1
            continue
        if label not in LABELS:
            stats[f"{split}/dropped_bad_label"] += 1
            continue

        key = normalize_key(text)
        if key in conflicting:
            stats[f"{split}/dropped_conflicting_label"] += 1
            continue
        if key in kept:
            if kept[key][1] != label:
                # Same text, different label -> ambiguous: drop every copy.
                del kept[key]
                conflicting.add(key)
                stats[f"{split}/dropped_conflicting_label"] += 2
            else:
                stats[f"{split}/dropped_duplicate"] += 1
            continue
        kept[key] = (text, label)
    return kept


def balance(examples: list[tuple[str, str]], max_per_class: int | None, rng: random.Random) -> list[tuple[str, str]]:
    """Take up to `max_per_class` examples of each label (all if None), then shuffle."""
    by_label: dict[str, list[tuple[str, str]]] = {label: [] for label in LABELS}
    for text, label in examples:
        by_label[label].append((text, label))

    out: list[tuple[str, str]] = []
    for label in LABELS:
        group = by_label[label]
        rng.shuffle(group)
        if max_per_class is not None and len(group) < max_per_class:
            logger.warning("Only %d '%s' examples available (asked for %d)", len(group), label, max_per_class)
        out.extend(group if max_per_class is None else group[:max_per_class])
    rng.shuffle(out)
    return out


def to_record(text: str, label: str, max_chars: int) -> dict[str, Any]:
    """One JSONL line.

    `prompt` + `completion` is TRL's "conversational prompt-completion" format: the trainer
    computes the loss ONLY on the completion (the one-word answer), not on the system prompt or
    the user text. `text` + `label` are kept as plain fields for evaluation and debugging.
    """
    return {
        "prompt": build_messages(text, max_chars),
        "completion": build_completion(label),
        "text": text,
        "label": label,
    }


def build_splits(raw: dict[str, Iterable[dict[str, Any]]], cfg: DataConfig) -> tuple[dict[str, list], Counter]:
    """Pure function (no I/O) implementing all cleaning steps. Unit-tested in tests/test_core.py."""
    stats: Counter = Counter()
    rng = random.Random(cfg.seed)
    cleaned = {split: clean_split(raw[split], stats, split) for split in SPLITS}

    # Step 4: leakage removal. Test wins over validation, validation wins over train.
    for key in list(cleaned["validation"]):
        if key in cleaned["test"]:
            del cleaned["validation"][key]
            stats["validation/dropped_overlaps_test"] += 1
    for key in list(cleaned["train"]):
        if key in cleaned["test"] or key in cleaned["validation"]:
            del cleaned["train"][key]
            stats["train/dropped_overlaps_eval"] += 1

    # Step 5: balancing.
    limits = {
        "train": cfg.max_train_per_class,
        "validation": cfg.max_validation_per_class,
        "test": cfg.max_test_per_class,
    }
    splits: dict[str, list] = {}
    for split in SPLITS:
        examples = balance(list(cleaned[split].values()), limits[split], rng)
        splits[split] = [to_record(text, label, cfg.max_chars) for text, label in examples]
        for _, label in examples:
            stats[f"{split}/final_{label}"] += 1
    return splits, stats


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_raw_aegis(dataset_name: str) -> dict[str, list[dict[str, Any]]]:
    """Download the dataset from the Hugging Face Hub (public, no token needed)."""
    from datasets import load_dataset  # imported lazily: only needed for this step

    ds = load_dataset(dataset_name)
    return {split: ds[split].to_list() for split in SPLITS}


def prepare(cfg: DataConfig) -> dict[str, Any]:
    raw = load_raw_aegis(cfg.dataset_name)
    splits, stats = build_splits(raw, cfg)

    out_dir = Path(cfg.output_dir)
    for split, records in splits.items():
        write_jsonl(out_dir / f"{split}.jsonl", records)
    summary = {"dataset": cfg.dataset_name, "stats": dict(sorted(stats.items()))}
    (out_dir / "stats.json").write_text(json.dumps(summary, indent=2))
    logger.info("Wrote %s", {s: len(r) for s, r in splits.items()})
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download + clean + balance Aegis 2.0 into JSONL splits.")
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    summary = prepare(load_config(args.config).data)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
