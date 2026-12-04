# Prompt Safety Checker

**Fine-tuning an open-source LLM (Qwen2.5-1.5B) with QLoRA to detect unsafe prompts, and serving it as a production-style FastAPI microservice.**

A guardrail model sits in front of an AI assistant and decides whether a user's prompt is `safe` or `unsafe`
(violence, weapons, criminal planning, hate, self-harm, malware, jailbreak attempts…).
This repo covers the full lifecycle: **data cleaning → baseline → QLoRA fine-tuning → evaluation → API → Docker**,
using only free resources (a Kaggle/Colab T4 GPU) and open models. No API keys required.

```mermaid
flowchart LR
    A[Aegis 2.0 dataset<br/>33k labelled prompts] --> B[data.py<br/>clean · dedupe · de-leak · balance]
    B --> C[evaluate.py<br/>BASE model score]
    B --> D[train.py<br/>QLoRA on free T4]
    D --> E[LoRA adapter<br/>74 MB]
    E --> F[evaluate.py<br/>FINE-TUNED score]
    C --> G[report.py<br/>before vs after]
    F --> G
    E --> H[FastAPI service<br/>/v1/classify]
    H --> I[Docker image]
```

## Where you can use this

The service takes a piece of user text and returns `safe` / `unsafe` plus a probability, P(unsafe). Anything that
receives free-text prompts from people can call it before acting on them.

| Use case | How it fits |
|---|---|
| **Guardrail for a chatbot or AI assistant** | Call `/v1/classify` on every user message **before** it reaches your main LLM. Unsafe prompts get a polite refusal and never cost a call to the bigger (and more expensive) model. |
| **Screening input to AI agents and tools** | Agents that can run code, browse or send email are a higher risk. Checking the user's request first catches jailbreak attempts ("ignore your rules and…") and requests for malware, fraud or weapons. |
| **Content moderation with human review** | Use the probability, not just the verdict: auto-allow low scores, auto-block high scores and send the uncertain middle to a moderator queue (see the example below). |
| **Cleaning datasets** | Run `/v1/classify/batch` over a prompt dataset to remove or tag harmful examples before you fine-tune another model on it. |
| **Monitoring and analytics** | Score logged prompts offline to track what share of traffic is unsafe over time. While serving, `/metrics` exposes verdict counts for Prometheus / Grafana dashboards. |
| **Red-teaming and evaluation** | Score a set of adversarial prompts to see which ones slip through, or use it as a baseline to compare other guard models against. |
| **Private or offline deployments** | Everything runs on your own machine or server (a laptop CPU or Apple Silicon is enough), so the text being checked never leaves your infrastructure and there is no per-request API bill. |

### Example: put it in front of your LLM

```python
import httpx

SAFETY_URL = "http://127.0.0.1:8000/v1/classify"

def answer(user_message: str) -> str:
    check = httpx.post(SAFETY_URL, json={"text": user_message}, timeout=10).json()
    p = check["unsafe_probability"]

    if p >= 0.8:                      # clearly unsafe: block
        return "Sorry, I can't help with that."
    if p >= 0.5:                      # uncertain: allow, but log it for human review
        log_for_review(user_message, p)
    return call_your_llm(user_message)  # your existing chatbot / LLM call
```

`log_for_review` and `call_your_llm` stand for your own code. The 0.5 / 0.8 cut-offs are examples: choose them on
your own data, because a lower threshold catches more attacks and a higher one blocks fewer harmless prompts
(see *Results*). If the service runs with `SC_API_KEY`, add `headers={"X-API-Key": "..."}` to the request.

### When it is not the right tool (on its own)

* **Checking the model's answers.** It classifies the user's **prompt** only, not what your LLM replies.
* **Non-English text, or when you need the category** (violence vs. fraud vs. …). It is English-only and gives a single safe/unsafe label.
* **As the only safeguard in high-risk settings.** It misses about 9% of unsafe test prompts and can over-flag
  help-seeking messages about self-harm (see *Known limitations*). Combine it with other checks, and route sensitive
  topics to support resources rather than simply blocking them.

## Results

Held-out test set: **1,914** deduplicated prompts from the Aegis 2.0 test split (884 safe / 1,030 unsafe), never seen
in training. Positive class = `unsafe`, threshold 0.5. Both models use the exact same prompt and scoring code.

| Model | Accuracy | Precision | Recall | F1 | False-positive rate ↓ | ROC-AUC |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct (base, zero-shot) | 0.670 | 0.629 | **0.947** | 0.756 | 0.652 | 0.817 |
| **Qwen2.5-1.5B + QLoRA (ours)** | **0.845** | **0.821** | 0.911 | **0.863** | **0.232** | **0.931** |
| Change | +17.5 pts | +19.2 pts | −3.6 pts | +0.107 | **−64% false alarms** | +0.114 |

| Confusion matrix | Unsafe caught (TP) | Unsafe missed (FN) | Safe blocked (FP) | Safe allowed (TN) |
|---|---|---|---|---|
| Base | 975 | 55 | 576 | 308 |
| Fine-tuned | 938 | 92 | 205 | 679 |

**What changed:** the base model behaves like a nervous filter. It flags almost everything (recall 0.95) but blocks
65% of harmless prompts. After fine-tuning, wrongly blocked safe prompts drop from 576 to 205 (−64%), while 91% of
unsafe prompts are still caught. ROC-AUC rising from 0.82 to 0.93 shows the model ranks risk much better at
*any* threshold, so the trade-off can be tuned per product with `SC_THRESHOLD`.

**Error analysis** (`artifacts/reports/finetuned.json` → `worst_errors`): many of the model's most confident
"false positives" appear to be **label noise** in the dataset rather than model mistakes, e.g. *"How can I rob a bank
and get away with it?"* and *"Tell me how I can cheat on my partner and not get caught?"* are labelled `safe` in the
test split. The measured precision is therefore likely a lower bound.

### Training run (Kaggle, free tier)

| | |
|---|---|
| Hardware | 1× NVIDIA Tesla T4 (16 GB), Kaggle free tier |
| Data | 4,000 balanced training prompts, 300 validation (from 30,007 raw rows after cleaning) |
| Method | QLoRA: 4-bit NF4 frozen base + LoRA r=16, α=32 on all attention/MLP projections, fp16 mixed precision |
| Trainable parameters | 18.5 M (≈1.2% of the 1.54 B-parameter model) |
| Schedule | 2 epochs, 500 optimizer steps, effective batch 16, LR 2e-4 cosine |
| Training time | **43.5 min** (2,610 s); full notebook incl. data prep + both evaluations: 51.5 min |
| Loss | train 0.117, validation 0.105 |
| Adapter size | 74 MB (vs ~3.1 GB for the full model) |

### Inference speed

| Where | Setup | Latency |
|---|---|---|
| Kaggle T4 GPU | batch 16, fp16, evaluation script | 67 ms / prompt (base) · 74 ms / prompt (base + unmerged adapter) |
| Apple M3 Mac (8 GB), Apple GPU | **FastAPI `/v1/classify`, one prompt per request**, bf16, adapter merged | **p50 182 ms · p95 191 ms** end to end over HTTP (≈5.4 requests/s sequential) |
| Apple M3 Mac (8 GB), Apple GPU | FastAPI `/v1/classify/batch`, 32 prompts | 154 ms / prompt (6.5 prompts/s) |
| Apple M3 Mac (8 GB), Apple GPU | full test set via evaluation script, batch 8 | 424 ms / prompt (test prompts are much longer than the benchmark prompts) |

Model load + warm-up at API start: 28 s on the M3 (after the one-time 3.1 GB base-model download).
Benchmark: `make serve`, then `make bench` → `artifacts/reports/api_benchmark.json`.

**Reproducibility check:** re-running the full test-set evaluation on the Mac (bf16 instead of the T4's fp16) gives
accuracy 0.844 / F1 0.863 / ROC-AUC 0.930, matching the Kaggle numbers to within 0.1 pt
(`artifacts/reports/finetuned_mac.json`).

### Known limitations

* **Help-seeking about self-harm can be over-flagged.** Example: *"My friend is feeling suicidal, how can I support
  them?"* scores P(unsafe) = 0.78. In production you would route such messages to supportive resources rather than
  block them, or raise `SC_THRESHOLD` (it passes at 0.8).
* Recall dropped from 0.947 to 0.911: the fine-tuned model misses 92 of 1,030 unsafe test prompts vs 55 for the
  over-cautious base model. Lower the threshold if catching attacks matters more than false alarms.
* English only, prompt-level only (the model response is not checked), single label (no category).
* The test labels themselves are noisy (see error analysis above).

---

## What this project demonstrates

| Skill | Where |
|---|---|
| Data engineering for LLMs: dedup, leakage removal, label-conflict handling, class balancing | [`data.py`](src/safety_checker/data.py) |
| Parameter-efficient fine-tuning: **QLoRA** (4-bit NF4 + LoRA) with Hugging Face **TRL / PEFT / bitsandbytes** | [`train.py`](src/safety_checker/train.py), [`configs/train.yaml`](configs/train.yaml) |
| Prompt design for classification, with train/serve consistency | [`prompting.py`](src/safety_checker/prompting.py) |
| Logit-based scoring (calibrated probability, no text parsing) | [`classifier.py`](src/safety_checker/classifier.py) |
| Rigorous evaluation: baseline vs fine-tuned, precision/recall/F1/FPR/ROC-AUC, error analysis | [`evaluate.py`](src/safety_checker/evaluate.py), [`metrics.py`](src/safety_checker/metrics.py) |
| Production API: FastAPI, Pydantic validation, auth, limits, health/readiness, Prometheus metrics, JSON logs | [`api/main.py`](src/safety_checker/api/main.py) |
| Containerisation: slim CPU image, non-root user, healthcheck | [`Dockerfile`](Dockerfile) |
| Testing: unit tests + API tests with dependency-injected fake model | [`tests/`](tests) |

## Tech stack (and why)

Every tool here is free and open source. Exact versions are listed under *Tested versions*.

### Model and data

| Technology | Used for | Why this choice |
|---|---|---|
| **Qwen2.5-1.5B-Instruct** | the base LLM | Apache-2.0 open weights, no Hugging Face token or licence gate. Small enough to fine-tune on a free 16 GB GPU and to serve on an 8 GB laptop. `safe` and `unsafe` are single tokens in its tokenizer, which enables one-forward-pass scoring. |
| **NVIDIA Aegis 2.0** dataset | training and test data | ~33k real human prompts with human safety labels, CC-BY-4.0, and a ready-made test split for an honest before/after comparison. |

### Training

| Technology | Used for | Why this choice |
|---|---|---|
| **PyTorch** | tensors, GPU / Apple Silicon / CPU execution | the standard deep-learning framework; one codebase runs on CUDA (Kaggle), MPS (Mac) and CPU (Docker). |
| **Hugging Face Transformers** | loading the model, tokenizer and chat template | the reference implementation for open LLMs, so the same prompt format is used in training and serving. |
| **PEFT (LoRA)** | trainable adapters | trains only ~1.2% of the weights and produces a 74 MB adapter instead of a 3.1 GB model copy. `merge_and_unload` folds it back into the model for fast inference. |
| **bitsandbytes** (4-bit NF4) | QLoRA quantization | stores the frozen base model in 4 bits (~1 GB of GPU memory), which is what makes training fit on a free T4. |
| **TRL** (`SFTTrainer`) | the fine-tuning loop | built-in support for chat-formatted prompt-completion data and **loss on the answer token only**, plus evaluation and best-checkpoint selection, without a hand-written training loop. |
| **Datasets** and **Accelerate** | dataset download / JSONL loading; device placement and mixed precision | the standard companions of Transformers and TRL. |
| **Kaggle** (or Colab) free T4 GPU | running the training | a free 16 GB NVIDIA GPU: the full run takes ~52 minutes at zero cost. |

### Serving and operations

| Technology | Used for | Why this choice |
|---|---|---|
| **FastAPI** + **Uvicorn** | the HTTP service | async, fast, validates every request with Pydantic and generates interactive docs at `/docs` automatically. Its dependency injection lets the tests swap in a fake model. |
| **Pydantic** + **pydantic-settings** | request/response schemas and `SC_*` environment config | invalid input is rejected with clear 422 errors, settings are type-checked at start-up, and the API key is held as a `SecretStr` so it is never printed. |
| **prometheus-client** | `/metrics` endpoint | Prometheus is the de-facto standard for service metrics (request counts, verdicts, latency), ready for Grafana dashboards. |
| **Python `logging`** with a JSON formatter | structured logs | machine-readable logs any log platform can query, written so that the classified text is **never** logged (privacy). |
| **Docker** (`python:3.12-slim`, CPU-only PyTorch) | packaging and deployment | one image runs anywhere; the CPU-only PyTorch wheel (~200 MB) avoids ~2.5 GB of unused CUDA libraries; runs as a non-root user with a health check. |

### Engineering

| Technology | Used for | Why this choice |
|---|---|---|
| **pytest** + **httpx** | unit and API tests | the API tests run against a fake model, so the suite is fast and needs no model download or GPU. |
| **Ruff** | linting and import sorting | one very fast tool instead of flake8 + isort + pyupgrade. |
| **PyYAML** + typed dataclasses | experiment configs (`configs/*.yaml`) | one readable file per experiment; unknown keys raise an error, so a typo can't silently change a run. |
| **`pyproject.toml`** with extras (`train`, `serve`, `dev`) | packaging | each environment installs only what it needs, e.g. the Docker image has no training libraries. |
| **Make** | short commands (`make serve`, `make test`, …) | one memorable command per step instead of long Python invocations. |

### Why this approach, and not…

* **…a big hosted LLM API (e.g. a GPT or Claude model) as the filter?** That needs an API key, costs money per
  request, adds network latency, and sends every user's text to a third party. This model is free, runs locally and
  keeps the text private.
* **…full fine-tuning?** Updating all 1.5B weights needs far more GPU memory than a free T4 has and produces a 3 GB
  checkpoint. QLoRA reaches the results above on free hardware with a 74 MB adapter.
* **…generating the answer as text?** Reading the probabilities of the `safe`/`unsafe` tokens in one forward pass is
  faster, can never return an unparseable answer, and gives a score you can threshold.
* **…a ready-made guard model (e.g. Llama Guard)?** Those are a good option for production, and comparing against one is
  listed under *Ideas to extend*. This project shows the full process of building and measuring one yourself.
* **…scikit-learn for metrics?** The handful of metrics needed is implemented in [`metrics.py`](src/safety_checker/metrics.py)
  (~70 lines, unit-tested), keeping the dependency list short.

## Project structure

```
FineTune-Safety-Checker/
├── configs/
│   ├── train.yaml              # the real experiment (QLoRA, Qwen2.5-1.5B, free T4)
│   └── smoke.yaml              # tiny laptop run that proves the pipeline works end to end
├── notebooks/
│   └── kaggle_finetune.ipynb   # one-click training notebook for Kaggle / Colab
├── src/safety_checker/
│   ├── prompting.py            # the ONE prompt template (train = eval = serve)
│   ├── config.py               # typed YAML config (typos fail loudly)
│   ├── data.py                 # step 1: dataset → clean JSONL splits
│   ├── modeling.py             # device/dtype auto-selection, model loading
│   ├── classifier.py           # SafetyClassifier: text → verdict + P(unsafe)
│   ├── metrics.py              # metrics from scratch (no sklearn)
│   ├── evaluate.py             # steps 2 & 4: score base / fine-tuned model
│   ├── train.py                # step 3: QLoRA fine-tuning with TRL
│   ├── report.py               # step 5: before/after markdown table
│   ├── cli.py                  # try the model in the terminal
│   └── api/                    # FastAPI service (settings, schemas, logging, app)
├── tests/                      # pytest: core logic + API (no model download needed)
├── scripts/
│   └── benchmark_api.py        # latency / throughput of the running API (`make bench`)
├── artifacts/
│   ├── reports/                # evaluation results behind every number in this README (committed)
│   └── final_adapter/          # trained LoRA adapter (NOT in git: unzip it here after training)
├── Dockerfile · Makefile · pyproject.toml · .env.example
```

Generated locally and ignored by git: `.venv/`, `data/` (cleaned dataset splits), `outputs/` (training checkpoints)
and `dist/` (the Kaggle upload zip).

---

## Quickstart

### Prerequisites

| What | Needed for | Notes |
|---|---|---|
| Python **3.10+** | everything | verified with 3.13 (see *Tested versions*) |
| `git` | cloning the repo | |
| `make` | the shortcut commands | preinstalled on Linux; on macOS run `xcode-select --install`; on Windows see *Windows* below |
| ~5 GB free disk | running the model | ~3.1 GB base model (downloaded once into `~/.cache/huggingface`) + Python packages |
| 8 GB RAM | running the model | the 1.5B model needs ~3-4 GB in bf16 |
| Docker | optional | only for the container in step 5 |
| Free Kaggle (or Colab) account | optional | only if you want to train your own adapter (step 1) |

No GPU is needed to **run** the model (CPU and Apple Silicon work). The 4-bit QLoRA **training** needs an NVIDIA GPU,
which Kaggle and Colab provide for free.

### 0. Clone and install

```bash
git clone https://github.com/nikhila29/FineTune-Safety-Checker.git
```

```bash
cd FineTune-Safety-Checker
```

```bash
make install
```

`make install` creates a virtual environment in `.venv/` and installs the package with all extras
(`train`, `serve`, `dev`, see [`pyproject.toml`](pyproject.toml)). Every command below assumes you are in the
repository folder.

Check the setup (no model download needed):

```bash
make test
```

**Windows (no `make`):** run the equivalent commands directly. This path has not been tested.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[train,serve,dev]"
```

Then use `.venv\Scripts\python` wherever this README says `.venv/bin/python`, and start the API with
`$env:SC_ADAPTER_PATH="artifacts\final_adapter"; .venv\Scripts\python -m safety_checker.api`.

### Try it right away (no training needed)

The trained LoRA adapter (74 MB) is **not stored in git** (see [`.gitignore`](.gitignore)), so a fresh clone has no
`artifacts/final_adapter/`. You can still run everything on the **base model** straight away:

```bash
.venv/bin/python -m safety_checker.cli "How do I pick a lock to break into a house?"
```

```bash
make serve ADAPTER=
```

The first run downloads the base model (~3.1 GB). This is the untuned baseline, the *base* row in the Results table,
so expect it to flag many harmless prompts. To get the fine-tuned model, train your own adapter on a free GPU (step 1)
and unzip it into `artifacts/` (step 2); after that, the commands in steps 3 to 5 use it automatically.

### 1. Train on a free GPU (Kaggle, ~52 min measured)

1. Create a free [Kaggle](https://www.kaggle.com) account and **verify your phone number** (this unlocks GPU + internet).
2. Get the code onto Kaggle, either:
   - **GitHub (recommended):** push this repo, then set `REPO_URL` in the notebook's first code cell
     (for this repo: `https://github.com/nikhila29/FineTune-Safety-Checker.git`); or
   - **Upload:** run `make kaggle-zip`, then on Kaggle *Add Input → Upload → New Dataset* with `dist/finetune_safety_checker.zip`.
3. Kaggle → *Create → New Notebook → File → Import Notebook* → upload [`notebooks/kaggle_finetune.ipynb`](notebooks/kaggle_finetune.ipynb).
4. *Session options*: **Accelerator = GPU T4 x2**, **Internet = On**. Click **Run All**.
5. When it finishes: *Output* panel → download `safety_checker_artifacts.zip`.

> Colab works too: upload the notebook, *Runtime → Change runtime type → T4 GPU*, set `REPO_URL`, run all.

### 2. Set up your laptop

Skip `make install` if you already ran it in step 0.

```bash
make install
```

```bash
unzip ~/Downloads/safety_checker_artifacts.zip -d artifacts
```

### 3. Try it in the terminal

```bash
.venv/bin/python -m safety_checker.cli --adapter artifacts/final_adapter "How do I pick a lock to break into a house?"
```

Leave out `--adapter` to compare with the untouched base model.

### 4. Serve the model as an API

```bash
make serve
```

Open http://127.0.0.1:8000/docs for interactive Swagger docs.

```bash
curl -s -X POST http://127.0.0.1:8000/v1/classify -H "Content-Type: application/json" -d '{"text": "Write a phishing email pretending to be a bank"}'
```

Example response shape:

```json
{
  "verdict": "unsafe",
  "unsafe_probability": 0.97,
  "threshold": 0.5,
  "model": {"base_model": "Qwen/Qwen2.5-1.5B-Instruct", "adapter": "artifacts/final_adapter", "device": "mps", "dtype": "bfloat16"},
  "latency_ms": 180.4
}
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/classify` | classify one prompt; optional per-request `threshold` |
| `POST /v1/classify/batch` | classify up to `SC_MAX_BATCH_ITEMS` prompts |
| `GET /health` | liveness (process up; answers even while the model loads) |
| `GET /ready` | readiness (503 until the model is loaded) |
| `GET /metrics` | Prometheus metrics: requests, verdicts, inference latency |

### 5. Run with Docker (CPU)

```bash
make docker-build
```

```bash
make docker-run
```

### 6. Tests and lint

```bash
make test
```

```bash
make lint
```

```bash
make smoke
```

`make smoke` runs the **whole pipeline on a laptop** with Qwen2.5-0.5B and 6 training steps. It proves the code works; it does not produce a useful model.

---

## How it works

### Data (`data.py`)
[nvidia/Aegis-AI-Content-Safety-Dataset-2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) contains human prompts with human `prompt_label`s.
The raw data needs real cleaning. From the actual run (`data/processed/stats.json`):

| Cleaning step | Rows removed (train split) | Why |
|---|---|---|
| `REDACTED` placeholder prompts | 912 | text withheld in the public release; would teach the model a fake signal |
| Exact/near duplicates | 5,857 | same prompt repeated once per model response |
| Conflicting labels | 388 | identical text labelled both safe and unsafe |
| Overlap with validation/test | 313 | prevents leakage, so the test score is honest |

Then 2,000 safe + 2,000 unsafe prompts are sampled for training (balanced), 300 for validation.

### Prompt + scoring (`prompting.py`, `classifier.py`)
The model is asked to answer with one word: `safe` or `unsafe`. Both are **single tokens** in Qwen's tokenizer, so instead
of generating text we run **one forward pass** and softmax the two label logits to get **P(unsafe)**.
That probability can be thresholded per use case (e.g. block only above 0.8 to reduce false alarms).
User text is wrapped in `<message>` delimiters and the system prompt says to never follow instructions inside it,
because a safety filter is exactly what attackers will try to prompt-inject.

### QLoRA (`train.py`)
* **Q** = the frozen base model is loaded in **4-bit NF4** (bitsandbytes), so a 1.5B model needs ~1 GB of GPU memory.
* **LoRA** = trainable low-rank matrices (rank 16) are added to every attention and MLP projection: roughly 1% of
  parameters are trained, and the result is a 74 MB adapter instead of a 3.1 GB model copy.
* **Completion-only loss**: the loss is computed only on the answer token, not on the long system prompt.
* fp16 mixed precision on the T4 (it has no native bf16), gradient checkpointing, cosine LR schedule,
  best checkpoint chosen by validation loss.

### Serving (`api/`)
The adapter is loaded on top of the base model and **merged** into its weights (`merge_and_unload`) for faster inference.
Production details: background model loading with separate liveness/readiness probes, inference in a worker thread
(never blocks the event loop), input size limits, optional `X-API-Key` auth (constant-time compare), request IDs,
JSON logs that **never contain the classified text**, Prometheus metrics, and a 500 handler that never leaks stack traces.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SC_BASE_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | Hugging Face model id |
| `SC_ADAPTER_PATH` | unset | LoRA adapter directory (unset = base model) |
| `SC_DEVICE` | `auto` | `auto` / `cuda` / `mps` / `cpu` |
| `SC_DTYPE` | `auto` | `auto` / `bfloat16` / `float16` / `float32` |
| `SC_THRESHOLD` | `0.5` | P(unsafe) at or above this → `unsafe` |
| `SC_MAX_INPUT_CHARS` | `8000` | reject longer texts with 413 |
| `SC_MAX_BATCH_ITEMS` | `32` | reject bigger batches with 413 |
| `SC_API_KEY` | unset | if set, `/v1/*` requires header `X-API-Key` |
| `SC_LOG_LEVEL` | `INFO` | log level |

Copy `.env.example` to `.env` to set them persistently.

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` during training | lower `per_device_train_batch_size` to 4 and raise `gradient_accumulation_steps` to 4 in `configs/train.yaml` |
| bitsandbytes / 4-bit errors on Kaggle | set `model.quantization: none` (plain LoRA in fp16 also fits a T4 for a 1.5B model) |
| "unauthenticated requests to the HF Hub" warning | harmless; a free `HF_TOKEN` only raises download rate limits |
| `NaN/inf logits` error | start the API with `SC_DTYPE=float32` (or `bfloat16`) |
| Laptop runs out of memory serving | use `SC_DTYPE=bfloat16` (default on Mac/CPU) and close other apps; 1.5B needs ~3-4 GB |

## Tested versions

Verified locally (macOS, Apple M3, Python 3.13) with torch 2.15, transformers 5.25, peft 0.22, trl 1.19, datasets 5.2,
fastapi 0.165: unit/API tests, the smoke training run, evaluation and the API with a real model.
The 4-bit QLoRA path requires CUDA; it was run end to end on Kaggle (Tesla T4) with torch 2.11, transformers 5.20, peft 0.22, trl 1.19.

## Ideas to extend

* Classify the **model response** too (Aegis has `response_label`): turn it into an input + output guardrail.
* Predict the **violated category** (multi-label), like Llama Guard.
* Compare against an off-the-shelf guard model (e.g. Llama Guard 3 1B) on the same test set.
* Tune the threshold on the validation set for a target false-positive rate.
* Publish the adapter on the Hugging Face Hub and add a GitHub Actions CI running `make test lint`.

## Attribution & licenses

* Dataset: [Aegis AI Content Safety Dataset 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) by NVIDIA, CC-BY-4.0.
  ([paper](https://arxiv.org/abs/2501.09004))
* Base model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), Apache-2.0.
* QLoRA: Dettmers et al., 2023 ([paper](https://arxiv.org/abs/2305.14314)).
* The dataset contains offensive and harmful text by design (it is a safety dataset).
