"""Per-call usage logs, request traces, and Prometheus metrics."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from .config import get_settings

logger = logging.getLogger("arbitration.observability")

REQUEST_LATENCY = Histogram(
    "arbitration_request_latency_seconds",
    "HTTP request latency in seconds.",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)
REQUEST_ERRORS = Counter(
    "arbitration_request_errors_total",
    "HTTP requests that returned a 5xx status or raised.",
    ["method", "path"],
)
REQUESTS = Counter(
    "arbitration_requests_total",
    "HTTP requests handled by the API.",
    ["method", "path", "status"],
)
LLM_CALL_LATENCY = Histogram(
    "arbitration_llm_call_latency_seconds",
    "Latency of one critic or adjudicator call.",
    ["critic", "adjudication_mode"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)
LLM_CALLS = Counter(
    "arbitration_llm_calls_total",
    "Critic and adjudicator calls.",
    ["critic", "adjudication_mode", "status"],
)
LLM_TOKENS = Counter(
    "arbitration_llm_tokens_total",
    "Tokens reported by the model backend, when usage is present.",
    ["critic", "adjudication_mode", "kind"],
)
LLM_TOKENS_UNAVAILABLE = Counter(
    "arbitration_llm_tokens_unavailable_total",
    "Calls that finished without token usage from the backend.",
    ["critic", "adjudication_mode"],
)
LLM_ERRORS = Counter(
    "arbitration_llm_errors_total",
    "Critic and adjudicator calls that raised.",
    ["critic", "adjudication_mode"],
)

_current_trace_id: ContextVar[str | None] = ContextVar("arbitration_trace_id", default=None)
_lock = threading.Lock()
_traces: dict[str, "RequestTrace"] = {}


@dataclass
class CallRecord:
    critic: str
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    error: str | None = None
    adjudication_mode: str = "always"

    def as_dict(self) -> dict[str, Any]:
        return {
            "critic": self.critic,
            "latency_s": round(self.latency_s, 6),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "error": self.error,
            "adjudication_mode": self.adjudication_mode,
        }


@dataclass
class RequestTrace:
    trace_id: str
    adjudication_mode: str
    calls: list[CallRecord] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, record: CallRecord) -> None:
        with self.lock:
            self.calls.append(record)

    def snapshot(self) -> list[CallRecord]:
        with self.lock:
            return list(self.calls)


def configure_logging() -> None:
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    logger.setLevel(level)


def start_trace(adjudication_mode: str) -> str:
    trace_id = uuid.uuid4().hex
    trace = RequestTrace(trace_id=trace_id, adjudication_mode=adjudication_mode)
    with _lock:
        _traces[trace_id] = trace
    return trace_id


def finish_trace(trace_id: str | None) -> list[CallRecord]:
    if not trace_id:
        return []
    with _lock:
        trace = _traces.pop(trace_id, None)
    if trace is None:
        return []
    return trace.snapshot()


def get_trace(trace_id: str | None) -> RequestTrace | None:
    if not trace_id:
        return None
    with _lock:
        return _traces.get(trace_id)


@contextmanager
def bind_trace(trace_id: str | None) -> Iterator[None]:
    token = _current_trace_id.set(trace_id)
    try:
        yield
    finally:
        _current_trace_id.reset(token)


def current_trace() -> RequestTrace | None:
    return get_trace(_current_trace_id.get())


def extract_usage(result: Any) -> tuple[int | None, int | None, int | None]:
    """Read token counts from an instructor result or a raw completion.

    Returns (prompt, completion, total). Any missing field stays None.
    """
    raw = getattr(result, "_raw_response", result)
    usage = getattr(raw, "usage", None) if raw is not None else None
    if usage is None:
        return None, None, None

    prompt = _as_int(getattr(usage, "prompt_tokens", None))
    completion = _as_int(getattr(usage, "completion_tokens", None))
    total = _as_int(getattr(usage, "total_tokens", None))
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    if prompt is None and completion is None and total is None:
        return None, None, None
    return prompt, completion, total


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def record_llm_call(
    critic: str,
    latency_s: float,
    result: Any = None,
    error: str | None = None,
) -> CallRecord:
    prompt, completion, total = extract_usage(result) if error is None else (None, None, None)
    trace = current_trace()
    mode = trace.adjudication_mode if trace is not None else "unknown"
    record = CallRecord(
        critic=critic,
        latency_s=latency_s,
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        error=error,
        adjudication_mode=mode,
    )
    if trace is not None:
        trace.add(record)

    status = "error" if error else "ok"
    LLM_CALLS.labels(critic=critic, adjudication_mode=mode, status=status).inc()
    LLM_CALL_LATENCY.labels(critic=critic, adjudication_mode=mode).observe(latency_s)
    if error:
        LLM_ERRORS.labels(critic=critic, adjudication_mode=mode).inc()
    elif total is None and prompt is None and completion is None:
        LLM_TOKENS_UNAVAILABLE.labels(critic=critic, adjudication_mode=mode).inc()
    else:
        if prompt is not None:
            LLM_TOKENS.labels(critic=critic, adjudication_mode=mode, kind="prompt").inc(prompt)
        if completion is not None:
            LLM_TOKENS.labels(critic=critic, adjudication_mode=mode, kind="completion").inc(completion)
        if total is not None:
            LLM_TOKENS.labels(critic=critic, adjudication_mode=mode, kind="total").inc(total)

    logger.info(
        "llm_call %s",
        json.dumps(record.as_dict(), separators=(",", ":")),
    )
    return record


def summarize_calls(calls: list[CallRecord]) -> dict[str, Any]:
    prompt = 0
    completion = 0
    total = 0
    tokens_available = False
    tokens_missing = 0
    latency = 0.0
    errors = 0
    for call in calls:
        latency += call.latency_s
        if call.error:
            errors += 1
        if call.total_tokens is None and call.prompt_tokens is None and call.completion_tokens is None:
            tokens_missing += 1
            continue
        tokens_available = True
        prompt += call.prompt_tokens or 0
        completion += call.completion_tokens or 0
        total += call.total_tokens or ((call.prompt_tokens or 0) + (call.completion_tokens or 0))
    summary: dict[str, Any] = {
        "calls": len(calls),
        "errors": errors,
        "latency_s": round(latency, 6),
        "tokens_available": tokens_available and tokens_missing == 0 and len(calls) > 0,
        "tokens_missing_calls": tokens_missing,
    }
    if summary["tokens_available"]:
        summary["prompt_tokens"] = prompt
        summary["completion_tokens"] = completion
        summary["total_tokens"] = total
    else:
        summary["prompt_tokens"] = None
        summary["completion_tokens"] = None
        summary["total_tokens"] = None
        summary["token_note"] = "token usage was not available from the backend"
    return summary


def log_request_summary(
    *,
    path: str,
    adjudication_mode: str,
    latency_s: float,
    calls: list[CallRecord],
    error: str | None = None,
) -> None:
    payload = {
        "event": "arbitrate_request",
        "path": path,
        "adjudication_mode": adjudication_mode,
        "latency_s": round(latency_s, 6),
        "error": error,
        "usage": summarize_calls(calls),
        "per_call": [call.as_dict() for call in calls],
    }
    logger.info("arbitrate_request %s", json.dumps(payload, separators=(",", ":")))


def observe_request(method: str, path: str, status_code: int, latency_s: float) -> None:
    route = normalize_path(path)
    REQUESTS.labels(method=method, path=route, status=str(status_code)).inc()
    REQUEST_LATENCY.labels(method=method, path=route).observe(latency_s)
    if status_code >= 500:
        REQUEST_ERRORS.labels(method=method, path=route).inc()


def observe_request_exception(method: str, path: str, latency_s: float) -> None:
    route = normalize_path(path)
    REQUESTS.labels(method=method, path=route, status="500").inc()
    REQUEST_LATENCY.labels(method=method, path=route).observe(latency_s)
    REQUEST_ERRORS.labels(method=method, path=route).inc()


def normalize_path(path: str) -> str:
    if path.startswith("/v1/arbitrations/"):
        return "/v1/arbitrations/{id}"
    return path


def metrics_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


def monotonic() -> float:
    return time.perf_counter()
