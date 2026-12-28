import threading

import pytest
from fastapi.testclient import TestClient

from api.main import app
from arbitration.schemas import ConfidenceLevel, Disagreement

from tests.conftest import make_report, make_verdict


class _Graph:
    def __init__(self):
        self.calls = []
        self._lock = threading.Lock()

    def invoke(self, state):
        with self._lock:
            self.calls.append(
                {
                    "llm_output": state["llm_output"],
                    "original_prompt": state.get("original_prompt"),
                }
            )
            number = len(self.calls)
        return {
            "arbitration_id": f"arb-{number}",
            "verdict": make_verdict(score=7, summary="Stored verdict."),
            "factual_report": make_report("Factual Accuracy Critic", 3, "fail"),
            "logical_report": make_report("Logical Consistency Critic", 8),
            "completeness_report": make_report("Completeness Critic", 8),
            "disagreements": [
                Disagreement(
                    critic_a="Factual Accuracy Critic",
                    critic_b="Logical Consistency Critic",
                    score_a=3,
                    score_b=8,
                    delta=5,
                    description="spread",
                )
            ],
        }


@pytest.fixture
def client(monkeypatch):
    graph = _Graph()
    monkeypatch.setattr("api.main.arbitration_graph", graph)
    with TestClient(app) as client:
        client.graph = graph
        yield client


def test_health_and_openapi(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/arbitrate" in paths
    assert "/v1/arbitrate/batch" in paths
    assert "/v1/arbitrations/{arbitration_id}" in paths
    assert "/v1/analytics" in paths
    assert "/health" in paths
    assert "/metrics" in paths


def test_metrics_exposes_latency_tokens_and_errors(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.text
    assert "arbitration_request_latency_seconds" in body
    assert "arbitration_llm_tokens_total" in body
    assert "arbitration_request_errors_total" in body
    assert "arbitration_llm_errors_total" in body


def test_arbitrate_persists_and_fetches(client):
    created = client.post(
        "/v1/arbitrate",
        json={
            "llm_output": "The capital of France is Berlin, which is incorrect.",
            "original_prompt": "Name the capital of France.",
        },
    )
    assert created.status_code == 200
    body = created.json()
    assert body["arbitration_id"] == "arb-1"
    assert body["verdict"]["overall_score"] == 7
    assert body["verdict"]["confidence"] == ConfidenceLevel.high.value
    assert body["critic_reports"][0]["critic_name"] == "Factual Accuracy Critic"
    assert body["critic_reports"][0]["verdict"] == "fail"
    assert body["disagreements"][0]["delta"] == 5
    assert client.graph.calls == [
        {
            "llm_output": "The capital of France is Berlin, which is incorrect.",
            "original_prompt": "Name the capital of France.",
        }
    ]

    fetched = client.get("/v1/arbitrations/arb-1")
    assert fetched.status_code == 200
    assert fetched.json()["verdict"]["summary"] == "Stored verdict."
    assert fetched.json()["arbitration_id"] == "arb-1"


def test_arbitrate_rejects_short_output(client):
    response = client.post("/v1/arbitrate", json={"llm_output": "too short"})
    assert response.status_code == 422
    assert client.graph.calls == []


def test_unknown_arbitration_is_404(client):
    response = client.get("/v1/arbitrations/missing")
    assert response.status_code == 404
    assert response.json()["detail"] == "Arbitration not found"


def test_batch_and_analytics(client):
    response = client.post(
        "/v1/arbitrate/batch",
        json={
            "items": [
                {"llm_output": "First output is long enough to pass."},
                {
                    "llm_output": "Second output is also long enough.",
                    "original_prompt": "Say something.",
                },
            ]
        },
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert [item["arbitration_id"] for item in results] == ["arb-1", "arb-2"]
    assert [call["original_prompt"] for call in client.graph.calls] == [None, "Say something."]

    stats = client.get("/v1/analytics").json()
    assert stats["total_arbitrations"] == 2
    assert stats["average_overall_score"] == 7
    assert stats["confidence_distribution"] == {"high": 2}
    assert stats["average_disagreements_per_arbitration"] == 1


def test_batch_rejects_empty_and_oversized(client):
    assert client.post("/v1/arbitrate/batch", json={"items": []}).status_code == 422
    oversized = [{"llm_output": "x" * 12} for _ in range(21)]
    assert client.post("/v1/arbitrate/batch", json={"items": oversized}).status_code == 422
    assert client.graph.calls == []


def test_optional_prompt_is_omitted(client):
    response = client.post(
        "/v1/arbitrate",
        json={"llm_output": "Paris is the capital of France today."},
    )
    assert response.status_code == 200
    assert client.graph.calls[0]["original_prompt"] is None


def test_adjudication_mode_is_optional_and_validated(client):
    omitted = client.post(
        "/v1/arbitrate",
        json={"llm_output": "Paris is the capital of France today."},
    )
    assert omitted.status_code == 200

    requested = client.post(
        "/v1/arbitrate",
        json={
            "llm_output": "Paris is the capital of France today.",
            "adjudication_mode": "on_disagreement",
        },
    )
    assert requested.status_code == 200

    rejected = client.post(
        "/v1/arbitrate",
        json={
            "llm_output": "Paris is the capital of France today.",
            "adjudication_mode": "sometimes",
        },
    )
    assert rejected.status_code == 422

    bad_rate = client.post(
        "/v1/arbitrate",
        json={
            "llm_output": "Paris is the capital of France today.",
            "adjudication_mode": "on_disagreement",
            "unanimous_audit_rate": 1.5,
        },
    )
    assert bad_rate.status_code == 422
