import pytest

from arbitration.audit import reset_audit_rng
from arbitration.config import get_settings
from arbitration.schemas import (
    ArbitrationVerdict,
    ArbitrateResponse,
    ConfidenceLevel,
    CriticReport,
    CriticVerdict,
    Disagreement,
)


@pytest.fixture(autouse=True)
def offline_env(tmp_path, monkeypatch):
    """Keep every test off Groq, W&B, and the repo's audit database."""
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("WANDB_API_KEY", "")
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "audit.db"))
    get_settings.cache_clear()
    reset_audit_rng()

    def refuse_llm(*args, **kwargs):
        raise AssertionError("LLM call attempted during offline tests")

    for target in (
        "arbitration.inference.call_model",
        "arbitration.critics.factual.call_model",
        "arbitration.critics.logical.call_model",
        "arbitration.critics.completeness.call_model",
        "arbitration.adjudicator.call_model",
    ):
        monkeypatch.setattr(target, refuse_llm)

    yield
    reset_audit_rng()
    get_settings.cache_clear()


def make_report(name, score, verdict="pass", reasoning="Checked."):
    return CriticReport(
        critic_name=name,
        score=score,
        verdict=CriticVerdict(verdict),
        flags=[],
        reasoning=reasoning,
    )


def make_verdict(score=7, confidence="high", summary="One paragraph."):
    return ArbitrationVerdict(
        overall_score=score,
        confidence=ConfidenceLevel(confidence),
        confirmed_issues=[],
        dismissed_flags=[],
        summary=summary,
    )


def make_response(arbitration_id="arb-1", score=7, disagreements=None):
    reports = [
        make_report("Factual Accuracy Critic", 8),
        make_report("Logical Consistency Critic", 7),
        make_report("Completeness Critic", 9),
    ]
    return ArbitrateResponse(
        arbitration_id=arbitration_id,
        verdict=make_verdict(score=score),
        critic_reports=reports,
        disagreements=disagreements
        if disagreements is not None
        else [
            Disagreement(
                critic_a="Factual Accuracy Critic",
                critic_b="Logical Consistency Critic",
                score_a=8,
                score_b=4,
                delta=4,
                description="Factual Accuracy Critic scored 8 but Logical Consistency Critic scored 4 (delta=4)",
            )
        ],
    )
