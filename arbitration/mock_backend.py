"""Deterministic critic backend used by offline load tests.

This path never calls Groq or Ollama. Token counts are derived from the
prompt text so a load test can report mock usage without inventing numbers
after the fact.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import TypeVar

from pydantic import BaseModel

from .config import get_settings
from .schemas import ConfidenceLevel, CriticReport, CriticVerdict

T = TypeVar("T", bound=BaseModel)


def mock_call_model(
    critic: str,
    system_prompt: str,
    user_message: str,
    response_model: type[T],
) -> T:
    settings = get_settings()
    delay_s = max(settings.mock_call_latency_ms, 0.0) / 1000.0
    if delay_s:
        time.sleep(delay_s)

    if critic == "adjudicator":
        parsed: BaseModel = _adjudicator_result(user_message)
    else:
        parsed = _critic_result(critic, user_message)

    if not isinstance(parsed, response_model):
        parsed = response_model.model_validate(parsed.model_dump())

    prompt_tokens = _token_count(system_prompt) + _token_count(user_message)
    completion_tokens = _token_count(parsed.model_dump_json())
    raw = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
    )
    object.__setattr__(parsed, "_raw_response", raw)
    return parsed  # type: ignore[return-value]


def _critic_result(critic: str, user_message: str) -> CriticReport:
    disagree = _should_disagree(user_message)
    if critic == "factual" and disagree:
        score = 3
        verdict = CriticVerdict.fail
        reasoning = "Mock factual critic found a planted contradiction."
    elif critic == "logical":
        score = 8
        verdict = CriticVerdict.pass_
        reasoning = "Mock logical critic found the reasoning consistent."
    elif critic == "completeness":
        score = 8 if disagree else 9
        verdict = CriticVerdict.pass_
        reasoning = "Mock completeness critic found the answer covered."
    else:
        score = 8
        verdict = CriticVerdict.pass_
        reasoning = "Mock factual critic found the claims consistent."

    names = {
        "factual": "Factual Accuracy Critic",
        "logical": "Logical Consistency Critic",
        "completeness": "Completeness Critic",
    }
    return CriticReport(
        critic_name=names.get(critic, critic),
        score=score,
        verdict=verdict,
        flags=[],
        reasoning=reasoning,
    )


def _adjudicator_result(user_message: str):
    from .adjudicator import AdjudicatorInput

    disagree = _should_disagree(user_message)
    if disagree:
        return AdjudicatorInput(
            overall_score=4,
            confidence=ConfidenceLevel.medium,
            confirmed_issues=[],
            dismissed_flags=[],
            summary="Mock adjudicator sided with the failing factual critic.",
        )
    return AdjudicatorInput(
        overall_score=8,
        confidence=ConfidenceLevel.high,
        confirmed_issues=[],
        dismissed_flags=[],
        summary="Mock adjudicator agreed with the passing critics.",
    )


def _should_disagree(text: str) -> bool:
    lowered = text.lower()
    return "berlin" in lowered or "disagree" in lowered


def _token_count(text: str) -> int:
    # Whitespace tokens, with a floor so empty strings still report usage.
    return max(1, len(text.split()))
