"""Step 5: turn evaluation JSONs into a before/after markdown table (paste it in your README).

python -m safety_checker.report artifacts/reports/base.json artifacts/reports/finetuned.json \
    --output artifacts/reports/results.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLUMNS = [
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1"),
    ("false_positive_rate", "False-positive rate"),
    ("roc_auc", "ROC-AUC"),
]


def render(reports: list[dict]) -> str:
    header = "| Model | " + " | ".join(title for _, title in COLUMNS) + " | ms / example |"
    sep = "|" + "---|" * (len(COLUMNS) + 2)
    lines = [header, sep]
    for rep in reports:
        m = rep["metrics"]
        cells = [f"{m[key]:.3f}" for key, _ in COLUMNS]
        lines.append(f"| {rep['name']} | " + " | ".join(cells) + f" | {rep['throughput']['ms_per_example']} |")

    n = reports[0]["metrics"]["n"]
    cm_lines = [
        "",
        f"Test examples: {n}. Positive class = unsafe. Threshold = {reports[0]['metrics']['threshold']}.",
        "",
    ]
    for rep in reports:
        cm = rep["metrics"]["confusion_matrix"]
        cm_lines.append(
            f"- **{rep['name']}** confusion matrix: TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']}"
        )
    return "\n".join(lines + cm_lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render evaluation reports as a markdown table.")
    parser.add_argument("reports", nargs="+", help="Evaluation JSON files, in the order to display")
    parser.add_argument("--output", default=None, help="Optional .md file to write")
    args = parser.parse_args(argv)

    reports = [json.loads(Path(p).read_text()) for p in args.reports]
    table = render(reports)
    print(table)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(table)


if __name__ == "__main__":
    main()
