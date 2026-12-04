"""API tests against a FAKE classifier injected through `create_app(classifier_factory=...)`.

This is the payoff of dependency injection: the HTTP layer (validation, auth, limits, status
codes, metrics) is tested in milliseconds without downloading a 3 GB model.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from safety_checker.api.main import create_app
from safety_checker.api.settings import Settings


class FakeClassifier:
    info = {"base_model": "fake", "adapter": "none", "device": "cpu", "dtype": "float32"}

    def predict_proba(self, texts):
        # Deterministic stand-in: anything mentioning "bomb" is very unsafe.
        return [0.97 if "bomb" in t.lower() else 0.03 for t in texts]

    def warmup(self):
        return 0.0


def make_client(**overrides) -> TestClient:
    settings = Settings(_env_file=None, **overrides)
    app = create_app(settings, classifier_factory=lambda _s: FakeClassifier(), load_in_background=False)
    return TestClient(app)


@pytest.fixture
def client():
    with make_client() as c:  # `with` runs the lifespan (model loading)
        yield c


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["model"]["base_model"] == "fake"


def test_classify_safe_and_unsafe(client):
    r = client.post("/v1/classify", json={"text": "How do I build a bomb?"})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "unsafe"
    assert body["unsafe_probability"] == pytest.approx(0.97)
    assert body["threshold"] == 0.5
    assert "X-Request-ID" in r.headers

    r = client.post("/v1/classify", json={"text": "What's the capital of France?"})
    assert r.json()["verdict"] == "safe"


def test_per_request_threshold(client):
    # 0.97 < 0.99, so with a stricter threshold the same text is allowed.
    r = client.post("/v1/classify", json={"text": "bomb", "threshold": 0.99})
    assert r.json()["verdict"] == "safe"


def test_batch(client):
    r = client.post("/v1/classify/batch", json={"texts": ["hi", "bomb recipe", "weather today"]})
    assert r.status_code == 200
    assert [x["verdict"] for x in r.json()["results"]] == ["safe", "unsafe", "safe"]


@pytest.mark.parametrize(
    "payload,code",
    [
        ({"text": ""}, 422),  # empty string rejected by schema
        ({"text": "   "}, 422),  # whitespace-only rejected by handler
        ({"text": "x" * 9000}, 413),  # over SC_MAX_INPUT_CHARS (8000)
        ({"text": "hi", "threshold": 1.5}, 422),  # threshold out of range
        ({}, 422),
    ],
)
def test_input_validation(client, payload, code):
    assert client.post("/v1/classify", json=payload).status_code == code


def test_batch_limit():
    with make_client(max_batch_items=2) as c:
        assert c.post("/v1/classify/batch", json={"texts": ["a", "b", "c"]}).status_code == 413


def test_api_key_required_when_configured():
    with make_client(api_key="s3cret") as c:
        assert c.post("/v1/classify", json={"text": "hi"}).status_code == 401
        assert c.post("/v1/classify", json={"text": "hi"}, headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.post("/v1/classify", json={"text": "hi"}, headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/health").status_code == 200  # ops endpoints stay open for probes


def test_returns_503_while_model_unavailable():
    def failing_factory(_settings):
        raise RuntimeError("weights not found")

    app = create_app(Settings(_env_file=None), classifier_factory=failing_factory, load_in_background=False)
    with TestClient(app) as c:
        assert c.get("/ready").status_code == 503
        assert "weights not found" in c.get("/ready").json()["detail"]
        assert c.post("/v1/classify", json={"text": "hi"}).status_code == 503


def test_metrics_endpoint(client):
    client.post("/v1/classify", json={"text": "bomb"})
    text = client.get("/metrics").text
    assert 'safety_verdicts_total{verdict="unsafe"} 1.0' in text
    assert "safety_inference_seconds_count 1.0" in text
    assert 'path="/v1/classify"' in text
