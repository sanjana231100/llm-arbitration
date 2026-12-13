import pytest
from pydantic import ValidationError

from arbitration.adjudicator import AdjudicatorInput
from arbitration.schemas import (
    ArbitrationVerdict,
    ConfidenceLevel,
    CriticReport,
    CriticVerdict,
    Severity,
)


CRITIC_JSON = """
{
  "critic_name": "Factual Accuracy Critic",
  "score": 4,
  "verdict": "fail",
  "flags": [
    {
      "quote": "The capital of France is Berlin.",
      "issue": "Berlin is not the capital of France.",
      "severity": "high",
      "evidence": "The capital is Paris."
    }
  ],
  "reasoning": "A central claim is false."
}
"""


VERDICT_JSON = """
{
  "overall_score": 4,
  "confidence": "low",
  "confirmed_issues": [
    {
      "quote": "The capital of France is Berlin.",
      "issue": "Berlin is not the capital of France.",
      "severity": "high",
      "evidence": "The capital is Paris.",
      "flagged_by": ["Factual Accuracy Critic"]
    }
  ],
  "dismissed_flags": [
    {
      "quote": "sits on the Seine",
      "issue": "missing population",
      "flagged_by": "Completeness Critic",
      "dismissal_reason": "The question did not ask for population."
    }
  ],
  "summary": "The capital is wrong, so the answer fails."
}
"""


def test_critic_report_parses_model_json():
    report = CriticReport.model_validate_json(CRITIC_JSON)
    assert report.critic_name == "Factual Accuracy Critic"
    assert report.score == 4
    assert report.verdict is CriticVerdict.fail
    assert report.flags[0].severity is Severity.high
    assert report.flags[0].quote == "The capital of France is Berlin."


def test_score_bounds():
    payload = {
        "critic_name": "Logical Consistency Critic",
        "score": 1,
        "verdict": "fail",
        "flags": [],
        "reasoning": "edge",
    }
    assert CriticReport.model_validate(payload).score == 1
    payload["score"] = 10
    payload["verdict"] = "pass"
    assert CriticReport.model_validate(payload).score == 10
    for bad in (0, 11, -1):
        payload["score"] = bad
        with pytest.raises(ValidationError):
            CriticReport.model_validate(payload)


def test_verdict_must_be_pass_or_fail():
    payload = {
        "critic_name": "Completeness Critic",
        "score": 6,
        "verdict": "maybe",
        "flags": [],
        "reasoning": "no",
    }
    with pytest.raises(ValidationError):
        CriticReport.model_validate(payload)


def test_adjudicator_payload_parses_into_verdict():
    parsed = AdjudicatorInput.model_validate_json(VERDICT_JSON)
    verdict = ArbitrationVerdict(
        overall_score=parsed.overall_score,
        confidence=parsed.confidence,
        confirmed_issues=parsed.confirmed_issues,
        dismissed_flags=parsed.dismissed_flags,
        summary=parsed.summary,
    )
    assert verdict.overall_score == 4
    assert verdict.confidence is ConfidenceLevel.low
    assert verdict.confirmed_issues[0].flagged_by == ["Factual Accuracy Critic"]
    assert verdict.dismissed_flags[0].flagged_by == "Completeness Critic"
    assert "fails" in verdict.summary


def test_confidence_and_verdict_score_bounds():
    with pytest.raises(ValidationError):
        AdjudicatorInput.model_validate_json(VERDICT_JSON.replace('"low"', '"certain"'))
    with pytest.raises(ValidationError):
        ArbitrationVerdict.model_validate(
            {
                "overall_score": 0,
                "confidence": "high",
                "confirmed_issues": [],
                "dismissed_flags": [],
                "summary": "no",
            }
        )


def test_flag_severity_must_be_known():
    payload = {
        "critic_name": "Factual Accuracy Critic",
        "score": 5,
        "verdict": "fail",
        "flags": [
            {
                "quote": "Berlin",
                "issue": "wrong",
                "severity": "critical",
                "evidence": "no",
            }
        ],
        "reasoning": "no",
    }
    with pytest.raises(ValidationError):
        CriticReport.model_validate(payload)
