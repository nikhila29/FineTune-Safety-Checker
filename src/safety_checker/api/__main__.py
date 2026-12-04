"""`python -m safety_checker.api` -> start the API with uvicorn.

One worker on purpose: each worker process would load its own copy of the model (~3 GB).
Scale out with more containers/replicas instead of more workers per container.
"""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Prompt Safety Checker API.")
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 inside Docker")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(
        "safety_checker.api.main:get_app",
        factory=True,
        host=args.host,
        port=args.port,
        workers=1,
        log_config=None,  # keep our JSON logging configuration
        access_log=False,  # our middleware already logs every request (without the body)
    )


if __name__ == "__main__":
    main()
