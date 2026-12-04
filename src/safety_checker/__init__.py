"""Prompt Safety Checker: a QLoRA fine-tuned small LLM that labels user prompts safe/unsafe.

Package layout (each module has one job, so training and serving share the exact same logic):

    prompting.py   the ONE prompt template used for training, evaluation and serving
    data.py        download Aegis 2.0 -> clean -> dedupe -> balance -> JSONL splits
    modeling.py    device / dtype selection and model + tokenizer loading
    classifier.py  SafetyClassifier: text -> (verdict, unsafe probability)
    metrics.py     accuracy / precision / recall / F1 / confusion matrix (no sklearn needed)
    train.py       QLoRA supervised fine-tuning with TRL's SFTTrainer
    evaluate.py    score a model (base or base+adapter) on the held-out test split
    report.py      before-vs-after markdown table for the README
    cli.py         command-line / interactive predictions
    api/           FastAPI service exposing the classifier over HTTP
"""

__version__ = "0.1.0"
