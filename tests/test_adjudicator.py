from arbitration.adjudicator import AdjudicatorInput, run_adjudicator
from arbitration.schemas import Disagreement

from tests.conftest import make_report


def _reports():
    return (
        make_report("Factual Accuracy Critic", 3, "fail", "The capital is wrong."),
        make_report("Logical Consistency Critic", 8, "pass", "The reasoning holds."),
        make_report("Completeness Critic", 8, "pass", "The question is answered."),
    )


def _install(monkeypatch, payload):
    captured = {}

    def fake_call_model(critic, system_prompt, user_message, response_model):
        captured["critic"] = critic
        captured["system_prompt"] = system_prompt
        captured["user_message"] = user_message
        captured["response_model"] = response_model
        return response_model.model_validate(payload)

    monkeypatch.setattr("arbitration.adjudicator.call_model", fake_call_model)
    return captured


def test_adjudicator_maps_parsed_verdict_and_disagreements(monkeypatch):
    captured = _install(
        monkeypatch,
        {
            "overall_score": 3,
            "confidence": "low",
            "confirmed_issues": [
                {
                    "quote": "Berlin",
                    "issue": "Wrong capital",
                    "severity": "high",
                    "evidence": "Paris",
                    "flagged_by": ["Factual Accuracy Critic"],
                }
            ],
            "dismissed_flags": [],
            "summary": "The factual error stands.",
        },
    )
    factual, logical, completeness = _reports()
    disagreements = [
        Disagreement(
            critic_a="Factual Accuracy Critic",
            critic_b="Logical Consistency Critic",
            score_a=3,
            score_b=8,
            delta=5,
            description="Factual Accuracy Critic scored 3 but Logical Consistency Critic scored 8 (delta=5)",
        )
    ]

    verdict = run_adjudicator(
        llm_output="The capital of France is Berlin.",
        factual_report=factual,
        logical_report=logical,
        completeness_report=completeness,
        disagreements=disagreements,
        original_prompt="Name the capital of France.",
    )

    assert captured["critic"] == "adjudicator"
    assert captured["response_model"] is AdjudicatorInput
    message = captured["user_message"]
    assert "Name the capital of France." in message
    assert "The capital of France is Berlin." in message
    assert "FACTUAL ACCURACY CRITIC (score: 3/10, verdict: CriticVerdict.fail)" in message
    assert "DETECTED DISAGREEMENTS" in message
    assert disagreements[0].description in message
    assert verdict.overall_score == 3
    assert verdict.confidence.value == "low"
    assert verdict.confirmed_issues[0].quote == "Berlin"
    assert verdict.summary == "The factual error stands."


def test_adjudicator_says_when_critics_agree(monkeypatch):
    captured = _install(
        monkeypatch,
        {
            "overall_score": 9,
            "confidence": "high",
            "confirmed_issues": [],
            "dismissed_flags": [],
            "summary": "Critics agree.",
        },
    )
    factual, logical, completeness = _reports()
    verdict = run_adjudicator(
        llm_output="Paris is the capital of France.",
        factual_report=factual,
        logical_report=logical,
        completeness_report=completeness,
        disagreements=[],
        original_prompt=None,
    )
    assert "No significant disagreements detected between critics." in captured["user_message"]
    assert "ORIGINAL PROMPT" not in captured["user_message"]
    assert verdict.overall_score == 9
    assert verdict.confirmed_issues == []
