import time

import instructor
from groq import Groq
from openai import OpenAI
from pydantic import BaseModel
from typing import TypeVar
from .config import get_settings
from .observability import record_llm_call

T = TypeVar("T", bound=BaseModel)

CRITIC_MODELS = {
    "factual": "openai/gpt-oss-120b",
    "logical": "qwen/qwen3.8-27b",
    "completeness": "openai/gpt-oss-20b",
    "adjudicator": "openai/gpt-oss-120b",
}

CRITIC_BACKENDS = ("live", "mock")


def resolve_critic_backend(backend: str | None = None) -> str:
    resolved = backend if backend is not None else get_settings().critic_backend
    if resolved not in CRITIC_BACKENDS:
        raise ValueError(
            f"critic_backend must be one of {CRITIC_BACKENDS}, got {resolved!r}"
        )
    return resolved


def _groq_client() -> instructor.Instructor:
    settings = get_settings()
    return instructor.from_groq(Groq(api_key=settings.groq_api_key), mode=instructor.Mode.JSON)


def _ollama_client() -> instructor.Instructor:
    settings = get_settings()
    return instructor.from_openai(
        OpenAI(
            base_url=f"{settings.ollama_base_url}/v1",
            api_key="ollama",
        )
    )


def _live_call_model(
    critic: str,
    system_prompt: str,
    user_message: str,
    response_model: type[T],
) -> T:
    settings = get_settings()

    if settings.groq_api_key:
        try:
            client = _groq_client()
            return client.chat.completions.create(
                model=CRITIC_MODELS[critic],
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                response_model=response_model,
                max_retries=3,
            )
        except Exception as e:
            print(f"Groq failed for {critic}: {e} — falling back to Ollama")

    try:
        client = _ollama_client()
        return client.chat.completions.create(
            model=settings.ollama_fallback_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            response_model=response_model,
            max_retries=2,
        )
    except Exception as e:
        raise RuntimeError(
            f"Both Groq and Ollama failed for critic '{critic}'. "
            f"Make sure GROQ_API_KEY is set or Ollama is running. Last error: {e}"
        )


def call_model(
    critic: str,
    system_prompt: str,
    user_message: str,
    response_model: type[T],
) -> T:
    started = time.perf_counter()
    result: T | None = None
    error: str | None = None
    try:
        if resolve_critic_backend() == "mock":
            from .mock_backend import mock_call_model

            result = mock_call_model(
                critic=critic,
                system_prompt=system_prompt,
                user_message=user_message,
                response_model=response_model,
            )
        else:
            result = _live_call_model(
                critic=critic,
                system_prompt=system_prompt,
                user_message=user_message,
                response_model=response_model,
            )
        return result
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record_llm_call(
            critic=critic,
            latency_s=time.perf_counter() - started,
            result=result,
            error=error,
        )
