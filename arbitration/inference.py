import instructor
from groq import Groq
from openai import OpenAI
from pydantic import BaseModel
from typing import TypeVar
from .config import get_settings

T = TypeVar("T", bound=BaseModel)

CRITIC_MODELS = {
    "factual": "openai/gpt-oss-120b",
    "logical": "qwen/qwen3.8-27b",
    "completeness": "openai/gpt-oss-20b",
    "adjudicator": "openai/gpt-oss-120b",
}


def _groq_client() -> instructor.Instructor:
    settings = get_settings()
    return instructor.from_groq(Groq(api_key=settings.groq_api_key), mode=instructor.Mode.MD_JSON)


def _ollama_client() -> instructor.Instructor:
    settings = get_settings()
    return instructor.from_openai(
        OpenAI(
            base_url=f"{settings.ollama_base_url}/v1",
            api_key="ollama",
        )
    )


def call_model(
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
