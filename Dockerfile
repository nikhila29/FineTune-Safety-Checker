# ---------------------------------------------------------------------------
# CPU inference image for the Prompt Safety Checker API.
#
#   docker build -t safety-checker .
#   docker run -p 8000:8000 \
#     -v "$PWD/artifacts/final_adapter:/models/adapter:ro" \
#     -v hf-cache:/home/app/.cache/huggingface \
#     safety-checker
#
# The base model (~3 GB) is downloaded from the Hugging Face Hub on first start and cached
# in the named volume, so restarts are fast. The adapter is mounted read-only, so you can
# ship a new adapter without rebuilding the image.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1) CPU-only PyTorch from the official CPU index: ~200 MB instead of ~2.5 GB of CUDA libraries.
#    Installed in its own layer so code changes don't trigger a re-download.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.3"

# 2) Project dependencies (serving extras only, no training libraries in the runtime image).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve]"

# 3) Run as a non-root user (basic container hardening).
RUN useradd --create-home --uid 1000 app
USER app

ENV SC_ADAPTER_PATH=/models/adapter \
    SC_DEVICE=cpu \
    SC_DTYPE=bfloat16

EXPOSE 8000

# Liveness check. start-period covers the first-start model download.
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

CMD ["python", "-m", "safety_checker.api", "--host", "0.0.0.0", "--port", "8000"]
