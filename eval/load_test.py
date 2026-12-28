"""Concurrency load test for the FastAPI arbitration API.

The default run starts a local server with the mocked critic backend, so it
needs no API keys and makes no live model calls.

    python eval/load_test.py
    python eval/load_test.py --concurrency 20 --requests 40 --compare-modes
    python eval/load_test.py --smoke
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MIN_CONCURRENCY = 10
MAX_CONCURRENCY = 50

AGREE_PAYLOAD = {
    "llm_output": "Paris is the capital of France and sits on the Seine.",
    "original_prompt": "What is the capital of France?",
}
DISAGREE_PAYLOAD = {
    "llm_output": "The capital of France is Berlin, which is a factual error.",
    "original_prompt": "What is the capital of France?",
}


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def parse_prometheus_samples(text: str, metric_name: str) -> list[tuple[dict[str, str], float]]:
    samples: list[tuple[dict[str, str], float]] = []
    prefix = metric_name
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not (line.startswith(prefix + "{") or line.startswith(prefix + " ")):
            continue
        labels: dict[str, str] = {}
        if "{" in line:
            label_blob = line[line.find("{") + 1 : line.rfind("}")]
            for part in _split_labels(label_blob):
                if "=" not in part:
                    continue
                key, value = part.split("=", 1)
                labels[key] = value.strip().strip('"')
            value_text = line[line.rfind("}") + 1 :].strip()
        else:
            value_text = line[len(prefix) :].strip()
        try:
            samples.append((labels, float(value_text.split()[0])))
        except (TypeError, ValueError, IndexError):
            continue
    return samples


def _split_labels(blob: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    for char in blob:
        if char == '"':
            in_quotes = not in_quotes
            current.append(char)
        elif char == "," and not in_quotes:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if current:
        parts.append("".join(current).strip())
    return parts


def sum_metric(text: str, metric_name: str, **want: str) -> float | None:
    samples = parse_prometheus_samples(text, metric_name)
    if not samples:
        return None
    total = 0.0
    matched = False
    for labels, value in samples:
        if all(labels.get(key) == expected for key, expected in want.items()):
            total += value
            matched = True
    return total if matched else 0.0


def token_report(metrics_text: str, adjudication_mode: str | None = None) -> dict[str, Any]:
    filters = {"adjudication_mode": adjudication_mode} if adjudication_mode else {}
    total = sum_metric(metrics_text, "arbitration_llm_tokens_total", kind="total", **filters)
    prompt = sum_metric(metrics_text, "arbitration_llm_tokens_total", kind="prompt", **filters)
    completion = sum_metric(metrics_text, "arbitration_llm_tokens_total", kind="completion", **filters)
    unavailable = sum_metric(metrics_text, "arbitration_llm_tokens_unavailable_total", **filters)
    calls_ok = sum_metric(metrics_text, "arbitration_llm_calls_total", status="ok", **filters)
    calls_err = sum_metric(metrics_text, "arbitration_llm_calls_total", status="error", **filters)

    token_metrics_present = any(value is not None for value in (total, prompt, completion, unavailable))
    if not token_metrics_present:
        return {
            "available": False,
            "note": "token usage was not available from the backend",
            "total_tokens": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "llm_calls": None,
        }

    recorded = (total or 0.0) + (prompt or 0.0) + (completion or 0.0)
    missing = unavailable or 0.0
    calls = (calls_ok or 0.0) + (calls_err or 0.0)
    if recorded <= 0.0:
        return {
            "available": False,
            "note": "token usage was not available from the backend",
            "total_tokens": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "llm_calls": calls,
            "calls_missing_tokens": missing,
        }

    return {
        "available": True,
        "note": None,
        "total_tokens": total if total is not None else (prompt or 0.0) + (completion or 0.0),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "llm_calls": calls,
        "calls_missing_tokens": missing,
    }


def summarize_run(
    *,
    latencies: list[float],
    statuses: list[int | None],
    errors: list[str],
    timeouts: int,
    elapsed_s: float,
    concurrency: int,
    adjudication_mode: str,
    metrics_text: str | None,
    backend: str,
) -> dict[str, Any]:
    completed = len(latencies)
    attempted = len(statuses) + timeouts
    error_count = sum(1 for status in statuses if status is None or status >= 400)
    rps = (completed / elapsed_s) if elapsed_s > 0 else 0.0
    tokens = token_report(metrics_text or "", adjudication_mode)
    return {
        "backend": backend,
        "adjudication_mode": adjudication_mode,
        "concurrency": concurrency,
        "attempted": attempted,
        "completed": completed,
        "errors": error_count,
        "timeouts": timeouts,
        "error_rate": (error_count / attempted) if attempted else 0.0,
        "timeout_rate": (timeouts / attempted) if attempted else 0.0,
        "elapsed_s": elapsed_s,
        "requests_per_second": rps,
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "latency_p99_s": percentile(latencies, 99),
        "tokens": tokens,
        "error_samples": errors[:5],
    }


def format_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "backend: mocked critic backend (no live model calls)",
        "",
        "| Mode | Concurrency | Requests | RPS | p50 (s) | p95 (s) | p99 (s) | Timeout rate | Error rate | Tokens | LLM calls |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in results:
        tokens = row["tokens"]
        if tokens.get("available"):
            token_cell = f"{int(tokens['total_tokens'])} mock tokens"
        else:
            token_cell = tokens.get("note") or "token usage was not available from the backend"
        calls = tokens.get("llm_calls")
        call_cell = "n/a" if calls is None else str(int(calls))
        lines.append(
            "| {mode} | {conc} | {req} | {rps:.2f} | {p50} | {p95} | {p99} | {timeout:.3f} | {error:.3f} | {tokens} | {calls} |".format(
                mode=row["adjudication_mode"],
                conc=row["concurrency"],
                req=row["attempted"],
                rps=row["requests_per_second"],
                p50=_fmt(row["latency_p50_s"]),
                p95=_fmt(row["latency_p95_s"]),
                p99=_fmt(row["latency_p99_s"]),
                timeout=row["timeout_rate"],
                error=row["error_rate"],
                tokens=token_cell,
                calls=call_cell,
            )
        )
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def start_mock_server(port: int, sqlite_path: str, log_path: str) -> subprocess.Popen:
    env = os.environ.copy()
    env["CRITIC_BACKEND"] = "mock"
    env["GROQ_API_KEY"] = ""
    env["ANTHROPIC_API_KEY"] = ""
    env["WANDB_API_KEY"] = ""
    env["SQLITE_PATH"] = sqlite_path
    env["ADJUDICATION_MODE"] = "always"
    env["UNANIMOUS_AUDIT_RATE"] = "0.0"
    env["LOG_LEVEL"] = "WARNING"
    env["PYTHONUNBUFFERED"] = "1"
    log_handle = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=ROOT,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    proc.log_handle = log_handle  # type: ignore[attr-defined]
    proc.log_path = log_path  # type: ignore[attr-defined]
    return proc


def wait_for_health(base_url: str, proc: subprocess.Popen | None, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    last_error = "server did not become ready"
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            log_path = getattr(proc, "log_path", None)
            output = ""
            if log_path and os.path.exists(log_path):
                with open(log_path, encoding="utf-8") as handle:
                    output = handle.read()
            raise RuntimeError(f"mock server exited before /health: {output}")
        try:
            response = httpx.get(f"{base_url}/health", timeout=1.0)
            if response.status_code == 200 and response.json().get("status") == "ok":
                return
            last_error = f"/health returned {response.status_code}"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(0.1)
    raise RuntimeError(last_error)


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    log_handle = getattr(proc, "log_handle", None)
    if log_handle is not None:
        log_handle.close()


async def _one_request(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[float | None, int | None, str | None, bool]:
    started = time.perf_counter()
    try:
        response = await client.post(url, json=payload, timeout=timeout_s)
        latency = time.perf_counter() - started
        if response.status_code >= 400:
            return latency, response.status_code, response.text[:200], False
        return latency, response.status_code, None, False
    except httpx.TimeoutException:
        return None, None, "timeout", True
    except Exception as exc:
        latency = time.perf_counter() - started
        return latency, None, f"{type(exc).__name__}: {exc}", False


async def run_concurrent(
    base_url: str,
    *,
    concurrency: int,
    requests: int,
    timeout_s: float,
    adjudication_mode: str,
) -> dict[str, Any]:
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    statuses: list[int | None] = []
    errors: list[str] = []
    timeouts = 0

    async with httpx.AsyncClient() as client:
        async def bound(index: int):
            payload = dict(DISAGREE_PAYLOAD if index % 2 else AGREE_PAYLOAD)
            payload["adjudication_mode"] = adjudication_mode
            payload["unanimous_audit_rate"] = 0.0
            async with semaphore:
                return await _one_request(
                    client,
                    f"{base_url}/v1/arbitrate",
                    payload,
                    timeout_s,
                )

        started = time.perf_counter()
        outcomes = await asyncio.gather(*[bound(i) for i in range(requests)])
        elapsed = time.perf_counter() - started

    for latency, status, error, timed_out in outcomes:
        if timed_out:
            timeouts += 1
            errors.append("timeout")
            continue
        statuses.append(status)
        if latency is not None:
            latencies.append(latency)
        if error:
            errors.append(error)

    metrics_text = None
    try:
        metrics_response = httpx.get(f"{base_url}/metrics", timeout=5.0)
        if metrics_response.status_code == 200:
            metrics_text = metrics_response.text
    except Exception:
        metrics_text = None

    return summarize_run(
        latencies=latencies,
        statuses=statuses,
        errors=errors,
        timeouts=timeouts,
        elapsed_s=elapsed,
        concurrency=concurrency,
        adjudication_mode=adjudication_mode,
        metrics_text=metrics_text,
        backend="mocked",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--url", default=None, help="Existing API base URL. Default starts a mocked local server.")
    parser.add_argument("--adjudication-mode", choices=("always", "on_disagreement"), default="always")
    parser.add_argument("--compare-modes", action="store_true", help="Run always and on_disagreement back to back.")
    parser.add_argument("--smoke", action="store_true", help="Short offline run used by CI.")
    parser.add_argument("--json-out", default=None)
    return parser.parse_args(argv)


def clamp_concurrency(value: int) -> int:
    if value < MIN_CONCURRENCY or value > MAX_CONCURRENCY:
        raise SystemExit(f"concurrency must be between {MIN_CONCURRENCY} and {MAX_CONCURRENCY}, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        args.concurrency = 10
        args.requests = 10
        args.compare_modes = True
        args.timeout = 10.0

    concurrency = clamp_concurrency(args.concurrency)
    if args.requests < 1:
        raise SystemExit("requests must be at least 1")

    proc = None
    tmp = None
    base_url = args.url
    try:
        if base_url is None:
            tmp = tempfile.TemporaryDirectory()
            port = _free_port()
            sqlite_path = os.path.join(tmp.name, "load_test.db")
            log_path = os.path.join(tmp.name, "server.log")
            proc = start_mock_server(port, sqlite_path, log_path)
            base_url = f"http://127.0.0.1:{port}"
            wait_for_health(base_url, proc)
            health = httpx.get(f"{base_url}/health", timeout=5.0)
            metrics = httpx.get(f"{base_url}/metrics", timeout=5.0)
            if health.status_code != 200:
                raise RuntimeError("/health failed")
            if metrics.status_code != 200 or "arbitration_request_latency_seconds" not in metrics.text:
                raise RuntimeError("/metrics failed")

        modes = ["always", "on_disagreement"] if args.compare_modes else [args.adjudication_mode]
        results = []
        for mode in modes:
            result = asyncio.run(
                run_concurrent(
                    base_url,
                    concurrency=concurrency,
                    requests=args.requests,
                    timeout_s=args.timeout,
                    adjudication_mode=mode,
                )
            )
            results.append(result)

        report = format_report(results)
        print(report)
        payload = {"backend": "mocked", "results": results}
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
        failed = any(row["errors"] or row["timeouts"] or row["completed"] == 0 for row in results)
        return 1 if failed else 0
    finally:
        stop_server(proc)
        if tmp is not None:
            tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
