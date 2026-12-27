import uuid

from arbitration.graph import _detect_disagreements, arbitration_graph
from arbitration.schemas import Disagreement

from tests.conftest import make_report, make_verdict


def _state(prompt="What is the capital of France?"):
    return {
        "llm_output": "Paris is the capital of France and sits on the Seine.",
        "original_prompt": prompt,
        "factual_report": None,
        "logical_report": None,
        "completeness_report": None,
        "disagreements": None,
        "verdict": None,
        "arbitration_id": None,
        "adjudication_mode": None,
        "unanimous_audit_rate": None,
        "escalated": None,
        "escalation_reason": None,
        "unanimous_override": None,
    }


def _patch_critics(monkeypatch, scores):
    seen = []

    def factual(output, prompt=None):
        seen.append(("factual", output, prompt))
        return make_report("raw factual", scores[0], "pass" if scores[0] >= 6 else "fail")

    def logical(output, prompt=None):
        seen.append(("logical", output, prompt))
        return make_report("raw logical", scores[1], "pass" if scores[1] >= 6 else "fail")

    def completeness(output, prompt=None):
        seen.append(("completeness", output, prompt))
        return make_report("raw completeness", scores[2], "pass" if scores[2] >= 6 else "fail")

    adjudicator_calls = []

    def adjudicator(**kwargs):
        adjudicator_calls.append(kwargs)
        return make_verdict(score=6, confidence="medium", summary="Settled.")

    monkeypatch.setattr("arbitration.graph.run_factual_critic", factual)
    monkeypatch.setattr("arbitration.graph.run_logical_critic", logical)
    monkeypatch.setattr("arbitration.graph.run_completeness_critic", completeness)
    monkeypatch.setattr("arbitration.graph.run_adjudicator", adjudicator)
    return seen, adjudicator_calls


def test_fanout_runs_three_critics_then_adjudicator(monkeypatch):
    seen, adjudicator_calls = _patch_critics(monkeypatch, (9, 4, 8))

    result = arbitration_graph.invoke(_state())

    assert sorted(name for name, _, _ in seen) == ["completeness", "factual", "logical"]
    assert {prompt for _, _, prompt in seen} == {"What is the capital of France?"}
    assert {output for _, output, _ in seen} == {
        "Paris is the capital of France and sits on the Seine."
    }
    assert result["factual_report"].critic_name == "Factual Accuracy Critic"
    assert result["logical_report"].critic_name == "Logical Consistency Critic"
    assert result["completeness_report"].critic_name == "Completeness Critic"
    uuid.UUID(result["arbitration_id"])

    assert len(adjudicator_calls) == 1
    handed = adjudicator_calls[0]
    assert handed["factual_report"].score == 9
    assert handed["logical_report"].score == 4
    assert handed["completeness_report"].score == 8
    assert handed["original_prompt"] == "What is the capital of France?"
    pairs = {(d.critic_a, d.critic_b, d.delta) for d in handed["disagreements"]}
    assert pairs == {
        ("Factual Accuracy Critic", "Logical Consistency Critic", 5),
        ("Logical Consistency Critic", "Completeness Critic", 4),
    }
    assert result["verdict"].summary == "Settled."
    assert result["disagreements"] == handed["disagreements"]
    assert result["escalated"] is True
    assert result["escalation_reason"] == "always"
    assert result["unanimous_override"] is False


def test_second_run_gets_a_new_arbitration_id(monkeypatch):
    _patch_critics(monkeypatch, (8, 8, 8))
    first = arbitration_graph.invoke(_state())
    second = arbitration_graph.invoke(_state(prompt=None))
    assert first["arbitration_id"] != second["arbitration_id"]
    assert second["factual_report"].score == 8


def test_close_scores_produce_no_disagreements(monkeypatch):
    _, adjudicator_calls = _patch_critics(monkeypatch, (8, 7, 9))
    result = arbitration_graph.invoke(_state(prompt=None))
    assert result["disagreements"] == []
    assert adjudicator_calls[0]["original_prompt"] is None
    assert adjudicator_calls[0]["disagreements"] == []


def test_disagreement_at_exact_threshold():
    state = {
        "factual_report": make_report("Factual Accuracy Critic", 8),
        "logical_report": make_report("Logical Consistency Critic", 5, "fail"),
        "completeness_report": make_report("Completeness Critic", 8),
    }
    found = _detect_disagreements(state)["disagreements"]
    assert [(d.critic_a, d.critic_b, d.score_a, d.score_b, d.delta) for d in found] == [
        ("Factual Accuracy Critic", "Logical Consistency Critic", 8, 5, 3),
        ("Logical Consistency Critic", "Completeness Critic", 5, 8, 3),
    ]
    assert found[0].description == (
        "Factual Accuracy Critic scored 8 but Logical Consistency Critic scored 5 (delta=3)"
    )
    assert all(isinstance(item, Disagreement) for item in found)


def test_default_mode_still_adjudicates_when_critics_agree(monkeypatch):
    _, adjudicator_calls = _patch_critics(monkeypatch, (8, 8, 9))
    result = arbitration_graph.invoke(_state())
    assert len(adjudicator_calls) == 1
    assert result["verdict"].summary == "Settled."
    assert result["escalated"] is True
    assert result["escalation_reason"] == "always"


def test_on_disagreement_skips_adjudicator_when_critics_agree(monkeypatch):
    _, adjudicator_calls = _patch_critics(monkeypatch, (8, 7, 9))
    state = _state()
    state["adjudication_mode"] = "on_disagreement"
    result = arbitration_graph.invoke(state)
    assert adjudicator_calls == []
    assert result["escalated"] is False
    assert result["escalation_reason"] is None
    assert result["unanimous_override"] is False
    assert result["verdict"].overall_score == 8
    assert result["verdict"].confidence.value == "high"
    assert "All three critics returned pass" in result["verdict"].summary


def test_on_disagreement_runs_adjudicator_when_verdicts_split(monkeypatch):
    _, adjudicator_calls = _patch_critics(monkeypatch, (9, 4, 8))
    state = _state()
    state["adjudication_mode"] = "on_disagreement"
    result = arbitration_graph.invoke(state)
    assert len(adjudicator_calls) == 1
    assert result["escalated"] is True
    assert result["escalation_reason"] == "disagreement"
    assert result["unanimous_override"] is False
    assert result["verdict"].summary == "Settled."


def test_scores_inside_threshold_are_not_disagreements():
    state = {
        "factual_report": make_report("Factual Accuracy Critic", 8),
        "logical_report": make_report("Logical Consistency Critic", 6),
        "completeness_report": make_report("Completeness Critic", 7),
    }
    found = _detect_disagreements(state)
    assert found["disagreements"] == []
    uuid.UUID(found["arbitration_id"])
