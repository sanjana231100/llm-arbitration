import random

import pytest

from arbitration.audit import (
    reset_audit_rng,
    resolve_unanimous_audit_rate,
    set_audit_rng,
    should_audit_unanimous,
)
from arbitration.config import get_settings
from arbitration.graph import arbitration_graph, decide_adjudication

from tests.conftest import make_report, make_verdict
from tests.test_graph import _patch_critics, _state


def test_resolve_unanimous_audit_rate_defaults_to_zero():
    assert resolve_unanimous_audit_rate() == 0.0
    assert resolve_unanimous_audit_rate(0.0) == 0.0
    assert resolve_unanimous_audit_rate(1.0) == 1.0
    assert resolve_unanimous_audit_rate(0.25) == 0.25


@pytest.mark.parametrize("rate", [-0.01, 1.01, 2, -1, float("nan")])
def test_resolve_unanimous_audit_rate_rejects_out_of_range(rate):
    with pytest.raises(ValueError, match="unanimous_audit_rate"):
        resolve_unanimous_audit_rate(rate)


def test_should_audit_unanimous_never_fires_at_zero():
    rng = random.Random(0)
    assert [should_audit_unanimous(0.0, rng) for _ in range(20)] == [False] * 20


def test_should_audit_unanimous_always_fires_at_one():
    rng = random.Random(0)
    assert [should_audit_unanimous(1.0, rng) for _ in range(20)] == [True] * 20


def test_fractional_audit_is_deterministic_with_a_seed():
    first = random.Random(7)
    second = random.Random(7)
    draws_a = [should_audit_unanimous(0.3, first) for _ in range(40)]
    draws_b = [should_audit_unanimous(0.3, second) for _ in range(40)]
    assert draws_a == draws_b
    assert any(draws_a)
    assert not all(draws_a)


def test_injected_rng_controls_graph_audit(monkeypatch):
    class _FixedRng:
        def __init__(self, values):
            self.values = list(values)

        def random(self):
            return self.values.pop(0)

    _, adjudicator_calls = _patch_critics(monkeypatch, (8, 8, 9))
    set_audit_rng(_FixedRng([0.05, 0.95]))
    audited_state = _state()
    audited_state["adjudication_mode"] = "on_disagreement"
    audited_state["unanimous_audit_rate"] = 0.1
    audited = arbitration_graph.invoke(audited_state)
    skipped = arbitration_graph.invoke({**_state(), "adjudication_mode": "on_disagreement", "unanimous_audit_rate": 0.1})
    assert len(adjudicator_calls) == 1
    assert audited["escalated"] is True
    assert audited["escalation_reason"] == "unanimous_audit"
    assert skipped["escalated"] is False
    assert skipped["escalation_reason"] is None


def test_audit_rate_one_routes_unanimous_cases_to_adjudicator(monkeypatch):
    _, adjudicator_calls = _patch_critics(monkeypatch, (8, 7, 9))
    state = _state()
    state["adjudication_mode"] = "on_disagreement"
    state["unanimous_audit_rate"] = 1.0
    result = arbitration_graph.invoke(state)
    assert len(adjudicator_calls) == 1
    assert result["escalation_reason"] == "unanimous_audit"
    assert result["verdict"].summary == "Settled."


def test_disagreement_still_escalates_when_audit_rate_is_zero(monkeypatch):
    _, adjudicator_calls = _patch_critics(monkeypatch, (9, 4, 8))
    state = _state()
    state["adjudication_mode"] = "on_disagreement"
    state["unanimous_audit_rate"] = 0.0
    result = arbitration_graph.invoke(state)
    assert len(adjudicator_calls) == 1
    assert result["escalation_reason"] == "disagreement"


def test_always_mode_ignores_audit_rate(monkeypatch):
    _, adjudicator_calls = _patch_critics(monkeypatch, (8, 8, 8))
    state = _state()
    state["adjudication_mode"] = "always"
    state["unanimous_audit_rate"] = 0.0
    result = arbitration_graph.invoke(state)
    assert len(adjudicator_calls) == 1
    assert result["escalation_reason"] == "always"


def test_unanimous_override_is_detected_when_adjudicator_flips_pass_fail(monkeypatch):
    _patch_critics(monkeypatch, (8, 8, 8))

    def adjudicator(**kwargs):
        return make_verdict(score=3, confidence="medium", summary="Override.")

    monkeypatch.setattr("arbitration.graph.run_adjudicator", adjudicator)
    state = _state()
    state["adjudication_mode"] = "on_disagreement"
    state["unanimous_audit_rate"] = 1.0
    result = arbitration_graph.invoke(state)
    assert result["escalation_reason"] == "unanimous_audit"
    assert result["unanimous_override"] is True
    assert result["verdict"].overall_score == 3


def test_seeded_settings_rng_is_repeatable(monkeypatch):
    monkeypatch.setenv("AUDIT_SEED", "11")
    get_settings.cache_clear()
    reset_audit_rng()
    first = [should_audit_unanimous(0.4) for _ in range(25)]
    reset_audit_rng()
    get_settings.cache_clear()
    second = [should_audit_unanimous(0.4) for _ in range(25)]
    assert first == second


def test_decide_adjudication_uses_state_rate():
    reports = {
        "factual_report": make_report("Factual Accuracy Critic", 8),
        "logical_report": make_report("Logical Consistency Critic", 8),
        "completeness_report": make_report("Completeness Critic", 8),
        "adjudication_mode": "on_disagreement",
        "unanimous_audit_rate": 0.0,
    }
    assert decide_adjudication(reports) == (False, None)
    reports["unanimous_audit_rate"] = 1.0
    assert decide_adjudication(reports) == (True, "unanimous_audit")
