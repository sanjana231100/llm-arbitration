import pytest

from arbitration.consensus import (
    agreed_score,
    consensus_verdict,
    critics_agree,
    median_score,
)
from arbitration.graph import resolve_adjudication_mode
from arbitration.schemas import CriticReport, CriticVerdict, Flag, Severity

from tests.conftest import make_report


def _reports(verdicts, scores=None):
    names = (
        "Factual Accuracy Critic",
        "Logical Consistency Critic",
        "Completeness Critic",
    )
    if scores is None:
        scores = [8 if verdict == "pass" else 3 for verdict in verdicts]
    return [
        make_report(name, score, verdict)
        for name, score, verdict in zip(names, scores, verdicts)
    ]


def test_critics_agree_only_when_verdicts_match():
    assert critics_agree(_reports(("pass", "pass", "pass")))
    assert critics_agree(_reports(("fail", "fail", "fail")))
    assert not critics_agree(_reports(("pass", "fail", "pass")))
    assert not critics_agree(_reports(("fail", "fail", "pass")))


def test_median_score_and_threshold_clamp():
    agreed_pass = _reports(("pass", "pass", "pass"), scores=(9, 8, 7))
    assert median_score(agreed_pass) == 8
    assert agreed_score(agreed_pass) == 8

    agreed_fail = _reports(("fail", "fail", "fail"), scores=(2, 3, 4))
    assert agreed_score(agreed_fail) == 3

    # Keep the agreed pass/fail even if a critic score sits on the other side.
    odd_pass = _reports(("pass", "pass", "pass"), scores=(2, 9, 9))
    assert median_score(odd_pass) == 9
    odd_pass_low = _reports(("pass", "pass", "pass"), scores=(2, 4, 5))
    assert agreed_score(odd_pass_low) == 6

    odd_fail = _reports(("fail", "fail", "fail"), scores=(8, 3, 3))
    assert agreed_score(odd_fail) == 3
    odd_fail_high = _reports(("fail", "fail", "fail"), scores=(8, 7, 6))
    assert agreed_score(odd_fail_high) == 5


def test_consensus_verdict_copies_critic_flags():
    reports = _reports(("fail", "fail", "fail"), scores=(3, 2, 4))
    reports[0] = CriticReport(
        critic_name="Factual Accuracy Critic",
        score=3,
        verdict=CriticVerdict.fail,
        flags=[
            Flag(
                quote="Berlin",
                issue="Wrong capital",
                severity=Severity.high,
                evidence="Paris",
            )
        ],
        reasoning="The capital is wrong.",
    )
    verdict = consensus_verdict(reports)
    assert verdict.overall_score == 3
    assert verdict.confidence.value == "high"
    assert verdict.dismissed_flags == []
    assert len(verdict.confirmed_issues) == 1
    assert verdict.confirmed_issues[0].quote == "Berlin"
    assert verdict.confirmed_issues[0].flagged_by == ["Factual Accuracy Critic"]
    assert "All three critics returned fail" in verdict.summary


def test_consensus_verdict_rejects_split_critics():
    with pytest.raises(ValueError, match="unanimous"):
        consensus_verdict(_reports(("pass", "fail", "pass")))


def test_resolve_adjudication_mode_defaults_to_always():
    assert resolve_adjudication_mode() == "always"
    assert resolve_adjudication_mode("on_disagreement") == "on_disagreement"
    with pytest.raises(ValueError, match="adjudication_mode"):
        resolve_adjudication_mode("sometimes")
