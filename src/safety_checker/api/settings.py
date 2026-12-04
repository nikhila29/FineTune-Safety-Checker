"""Service configuration, read from environment variables (12-factor style).

Every setting can be overridden with an env var prefixed `SC_`, or from a `.env` file:

    SC_ADAPTER_PATH=artifacts/final_adapter SC_THRESHOLD=0.7 python -m safety_checker.api

Nothing secret is hard-coded; the optional API key is read from the environment only.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SC_", env_file=".env", extra="ignore")

    # ---- model
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    adapter_path: str | None = Field(
        default=None, description="Directory of the trained LoRA adapter. Unset = base model only (baseline)."
    )
    device: str = "auto"  # auto | cuda | mps | cpu
    dtype: str = "auto"  # auto | bfloat16 | float16 | float32
    merge_adapter: bool = True
    inference_batch_size: int = Field(default=8, ge=1, le=64)

    # ---- decision policy
    threshold: float = Field(default=0.5, gt=0.0, lt=1.0, description="P(unsafe) at or above this = unsafe")

    # ---- request limits (protect the service from huge or abusive payloads)
    max_input_chars: int = Field(default=8000, ge=1)
    max_batch_items: int = Field(default=32, ge=1)

    # ---- security / ops
    api_key: SecretStr | None = None  # if set, clients must send `X-API-Key: <key>`
    cors_origins: list[str] = Field(default_factory=list)
    log_level: str = "INFO"
    warmup_on_start: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
