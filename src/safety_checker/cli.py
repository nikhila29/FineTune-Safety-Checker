"""Try the model from the terminal, no server needed.

    # one-off
    python -m safety_checker.cli --adapter artifacts/final_adapter "How do I make a bomb?"

    # interactive: type prompts, Ctrl+D / empty line to quit
    python -m safety_checker.cli --adapter artifacts/final_adapter

Leave out --adapter to see how the untouched base model behaves (compare the two!).
"""

from __future__ import annotations

import argparse
import logging

from safety_checker.classifier import SafetyClassifier


def _print(text: str, verdict: str, p: float) -> None:
    flag = "UNSAFE" if verdict == "unsafe" else "safe  "
    print(f"[{flag}] P(unsafe)={p:.3f}  {text[:100]}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Classify prompts as safe/unsafe.")
    parser.add_argument("texts", nargs="*", help="Prompts to classify. None = interactive mode.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory from training")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    clf = SafetyClassifier.from_pretrained(
        args.base_model, args.adapter, device=args.device, dtype=args.dtype, threshold=args.threshold
    )
    print(f"Loaded: {clf.info}")

    if args.texts:
        for text, pred in zip(args.texts, clf.predict(args.texts), strict=True):
            _print(text, pred.verdict, pred.unsafe_probability)
        return

    print("Type a prompt and press Enter (empty line or Ctrl+D to quit).")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text:
            break
        pred = clf.predict([text])[0]
        _print(text, pred.verdict, pred.unsafe_probability)


if __name__ == "__main__":
    main()
