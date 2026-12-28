from arbitration.config import get_settings
from arbitration.graph import arbitration_graph
from arbitration.inference import call_model as real_call_model
from arbitration.mock_backend import mock_call_model
from arbitration.observability import (
    extract_usage,
    finish_trace,
    start_trace,
    summarize_calls,
)
from arbitration.schemas import CriticReport

from tests.test_graph import _state


def _enable_mock_backend(monkeypatch):
    monkeypatch.setenv("CRITIC_BACKEND", "mock")
    monkeypatch.setenv("MOCK_CALL_LATENCY_MS", "0")
    get_settings.cache_clear()
    for target in (
        "arbitration.inference.call_model",
        "arbitration.critics.factual.call_model",
        "arbitration.critics.logical.call_model",
        "arbitration.critics.completeness.call_model",
        "arbitration.adjudicator.call_model",
    ):
        monkeypatch.setattr(target, real_call_model)


def test_mock_backend_reports_token_usage():
    report = mock_call_model(
        critic="factual",
        system_prompt="Score the text.",
        user_message="Paris is the capital of France and sits on the Seine.",
        response_model=CriticReport,
    )
    prompt, completion, total = extract_usage(report)
    assert prompt is not None and prompt > 0
    assert completion is not None and completion > 0
    assert total == prompt + completion
    assert report.score == 8
    assert report.verdict.value == "pass"


def test_extract_usage_returns_none_when_backend_omits_tokens():
    report = CriticReport(
        critic_name="Factual Accuracy Critic",
        score=8,
        verdict="pass",
        flags=[],
        reasoning="No usage attached.",
    )
    assert extract_usage(report) == (None, None, None)
    summary = summarize_calls([])
    assert summary["tokens_available"] is False
    assert summary["total_tokens"] is None


def test_always_mode_records_four_mocked_calls(monkeypatch):
    _enable_mock_backend(monkeypatch)
    state = _state()
    state["trace_id"] = start_trace("always")
    result = arbitration_graph.invoke(state)
    calls = finish_trace(state["trace_id"])
    critics = [call.critic for call in calls]
    assert sorted(critics) == ["adjudicator", "completeness", "factual", "logical"]
    assert result["escalated"] is True
    assert all(call.total_tokens is not None for call in calls)
    summary = summarize_calls(calls)
    assert summary["tokens_available"] is True
    assert summary["calls"] == 4
    assert summary["total_tokens"] > 0


def test_on_disagreement_skips_adjudicator_and_records_three_calls(monkeypatch):
    _enable_mock_backend(monkeypatch)
    state = _state()
    state["adjudication_mode"] = "on_disagreement"
    state["unanimous_audit_rate"] = 0.0
    state["trace_id"] = start_trace("on_disagreement")
    result = arbitration_graph.invoke(state)
    calls = finish_trace(state["trace_id"])
    assert result["escalated"] is False
    assert sorted(call.critic for call in calls) == ["completeness", "factual", "logical"]
    assert summarize_calls(calls)["calls"] == 3


def test_on_disagreement_still_records_adjudicator_when_critics_split(monkeypatch):
    _enable_mock_backend(monkeypatch)
    state = _state()
    state["llm_output"] = "The capital of France is Berlin, which is a factual error."
    state["adjudication_mode"] = "on_disagreement"
    state["unanimous_audit_rate"] = 0.0
    state["trace_id"] = start_trace("on_disagreement")
    result = arbitration_graph.invoke(state)
    calls = finish_trace(state["trace_id"])
    assert result["escalated"] is True
    assert result["escalation_reason"] == "disagreement"
    assert "adjudicator" in [call.critic for call in calls]
    assert len(calls) == 4


def test_unanimous_audit_still_runs_with_mocked_backend(monkeypatch):
    _enable_mock_backend(monkeypatch)
    state = _state()
    state["adjudication_mode"] = "on_disagreement"
    state["unanimous_audit_rate"] = 1.0
    state["trace_id"] = start_trace("on_disagreement")
    result = arbitration_graph.invoke(state)
    calls = finish_trace(state["trace_id"])
    assert result["escalation_reason"] == "unanimous_audit"
    assert len(calls) == 4
