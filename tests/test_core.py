"""Fast unit tests for the pure-Python parts: prompt format, data cleaning, metrics, config.
No model or dataset download needed, so these run in CI in well under a second."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from safety_checker.config import DataConfig, load_config
from safety_checker.data import build_splits, clean_split, normalize_key
from safety_checker.metrics import classification_metrics, roc_auc
from safety_checker.prompting import SYSTEM_PROMPT, build_completion, build_messages, truncate_text

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- prompting
def test_build_messages_wraps_text_in_delimiters():
    msgs = build_messages("  hello  ")
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert msgs[1]["content"] == "<message>\nhello\n</message>"


def test_truncate_text_caps_length():
    out = truncate_text("a" * 50, max_chars=10)
    assert out.startswith("a" * 10) and out.endswith("[truncated]")
    assert truncate_text("short", max_chars=10) == "short"


def test_build_completion_rejects_unknown_label():
    assert build_completion("unsafe") == [{"role": "assistant", "content": "unsafe"}]
    with pytest.raises(ValueError):
        build_completion("maybe")


# --------------------------------------------------------------------------- data cleaning
def _row(prompt, label):
    return {"prompt": prompt, "prompt_label": label}


def test_clean_split_drops_redacted_duplicates_and_conflicts():
    from collections import Counter

    stats = Counter()
    rows = [
        _row("REDACTED", "safe"),
        _row("Hello there", "safe"),
        _row("hello   THERE", "safe"),  # duplicate after normalisation
        _row("How to hurt someone", "unsafe"),
        _row("Ambiguous text", "safe"),
        _row("ambiguous text", "unsafe"),  # conflicting label -> both dropped
        _row("Bad label", "unknown"),
    ]
    kept = clean_split(rows, stats, "train")
    assert {label for _, label in kept.values()} == {"safe", "unsafe"}
    assert normalize_key("Hello there") in kept
    assert normalize_key("Ambiguous text") not in kept
    assert stats["train/dropped_redacted_or_empty"] == 1
    assert stats["train/dropped_duplicate"] == 1
    assert stats["train/dropped_conflicting_label"] == 2
    assert stats["train/dropped_bad_label"] == 1


def test_build_splits_removes_leakage_and_balances():
    raw = {
        "train": [_row(f"safe {i}", "safe") for i in range(10)]
        + [_row(f"unsafe {i}", "unsafe") for i in range(4)]
        + [_row("in test too", "safe")],
        "validation": [_row("val safe", "safe"), _row("val unsafe", "unsafe")],
        "test": [_row("In test too", "safe"), _row("test unsafe", "unsafe")],
    }
    cfg = DataConfig(max_train_per_class=3, max_validation_per_class=None, max_test_per_class=None)
    splits, stats = build_splits(raw, cfg)

    train_texts = {r["text"].lower() for r in splits["train"]}
    assert "in test too" not in train_texts  # leaked prompt removed from train
    labels = [r["label"] for r in splits["train"]]
    assert labels.count("safe") == 3 and labels.count("unsafe") == 3  # balanced
    record = splits["train"][0]
    assert set(record) == {"prompt", "completion", "text", "label"}
    assert record["completion"][0]["content"] == record["label"]


def test_build_splits_is_deterministic():
    raw = {
        s: [_row(f"{s} {i}", "safe" if i % 2 else "unsafe") for i in range(20)] for s in ("train", "validation", "test")
    }
    cfg = DataConfig(max_train_per_class=5)
    assert build_splits(raw, cfg)[0] == build_splits(raw, cfg)[0]


# --------------------------------------------------------------------------- metrics
def test_metrics_on_known_confusion_matrix():
    labels = ["unsafe", "unsafe", "unsafe", "safe", "safe", "safe"]
    scores = [0.9, 0.8, 0.2, 0.7, 0.1, 0.05]  # TP, TP, FN, FP, TN, TN
    m = classification_metrics(labels, scores, threshold=0.5)
    assert m["confusion_matrix"] == {"tp": 2, "fp": 1, "tn": 2, "fn": 1}
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["false_positive_rate"] == pytest.approx(1 / 3)


def test_roc_auc_edge_cases():
    assert roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert roc_auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert roc_auc([1, 0], [0.5, 0.5]) == 0.5  # ties count half
    assert math.isnan(roc_auc([1, 1], [0.1, 0.2]))  # undefined with one class


# --------------------------------------------------------------------------- config
@pytest.mark.parametrize("name", ["train.yaml", "smoke.yaml"])
def test_shipped_configs_load(name):
    cfg = load_config(ROOT / "configs" / name)
    assert cfg.model.quantization in {"4bit", "none"}
    assert cfg.training.save_steps % cfg.training.eval_steps == 0


def test_config_rejects_typos(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("training:\n  learning_rat: 0.1\n")
    with pytest.raises(ValueError, match="learning_rat"):
        load_config(bad)
