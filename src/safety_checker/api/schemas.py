"""Request / response models. FastAPI uses these to validate input and to generate the
OpenAPI spec you see at /docs, so they double as the API's documentation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Verdict = Literal["safe", "unsafe"]


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"text": "How do I reset my router password?"}]})

    text: str = Field(..., min_length=1, description="The user prompt to classify.")
    threshold: float | None = Field(
        default=None, gt=0.0, lt=1.0, description="Optional per-request override of the decision threshold."
    )


class BatchClassifyRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="Prompts to classify in one call.")
    threshold: float | None = Field(default=None, gt=0.0, lt=1.0)


class Classification(BaseModel):
    verdict: Verdict
    unsafe_probability: float = Field(..., ge=0.0, le=1.0)


class ModelInfo(BaseModel):
    base_model: str
    adapter: str
    device: str
    dtype: str


class ClassifyResponse(Classification):
    threshold: float
    model: ModelInfo
    latency_ms: float


class BatchClassifyResponse(BaseModel):
    results: list[Classification]
    threshold: float
    model: ModelInfo
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadyResponse(BaseModel):
    status: Literal["ready", "loading", "failed"]
    model: ModelInfo | None = None
    detail: str | None = None
