from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from contextlib import asynccontextmanager
from arbitration.schemas import (
    ArbitrateRequest,
    ArbitrateResponse,
    BatchArbitrateRequest,
    BatchArbitrateResponse,
)
from arbitration.audit import resolve_unanimous_audit_rate
from arbitration.graph import arbitration_graph, resolve_adjudication_mode
from arbitration.storage import init_db, save_arbitration, get_arbitration, get_analytics
from arbitration.analytics import log_arbitration
from arbitration.state import ArbitrationState
from arbitration.observability import (
    configure_logging,
    finish_trace,
    log_request_summary,
    metrics_payload,
    monotonic,
    observe_request,
    observe_request_exception,
    start_trace,
)
import asyncio
import time


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    await init_db()
    yield


app = FastAPI(
    title="LLM Arbitration System",
    description="Multi-agent LLM output evaluation with parallel critic dispatch and confidence-scored verdicts.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def record_request_metrics(request: Request, call_next):
    started = monotonic()
    try:
        response = await call_next(request)
    except Exception:
        observe_request_exception(request.method, request.url.path, monotonic() - started)
        raise
    observe_request(
        request.method,
        request.url.path,
        response.status_code,
        monotonic() - started,
    )
    return response


def _run_arbitration(request: ArbitrateRequest) -> ArbitrateResponse:
    mode = resolve_adjudication_mode(request.adjudication_mode)
    trace_id = start_trace(mode)
    started = time.perf_counter()
    error = None
    try:
        initial_state: ArbitrationState = {
            "llm_output": request.llm_output,
            "original_prompt": request.original_prompt,
            "factual_report": None,
            "logical_report": None,
            "completeness_report": None,
            "disagreements": None,
            "verdict": None,
            "arbitration_id": None,
            "adjudication_mode": mode,
            "unanimous_audit_rate": resolve_unanimous_audit_rate(request.unanimous_audit_rate),
            "escalated": None,
            "escalation_reason": None,
            "unanimous_override": None,
            "trace_id": trace_id,
        }

        result = arbitration_graph.invoke(initial_state)

        response = ArbitrateResponse(
            arbitration_id=result["arbitration_id"],
            verdict=result["verdict"],
            critic_reports=[
                result["factual_report"],
                result["logical_report"],
                result["completeness_report"],
            ],
            disagreements=result["disagreements"],
            escalated=bool(result.get("escalated", True)),
            escalation_reason=result.get("escalation_reason"),
            unanimous_override=bool(result.get("unanimous_override", False)),
        )
        return response
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        calls = finish_trace(trace_id)
        log_request_summary(
            path="/v1/arbitrate",
            adjudication_mode=mode,
            latency_s=time.perf_counter() - started,
            calls=calls,
            error=error,
        )


@app.post("/v1/arbitrate", response_model=ArbitrateResponse)
async def arbitrate(request: ArbitrateRequest):
    response = await asyncio.to_thread(_run_arbitration, request)
    await save_arbitration(request.llm_output, request.original_prompt, response)
    log_arbitration(response)
    return response


@app.post("/v1/arbitrate/batch", response_model=BatchArbitrateResponse)
async def arbitrate_batch(request: BatchArbitrateRequest):
    tasks = [asyncio.to_thread(_run_arbitration, item) for item in request.items]
    results = await asyncio.gather(*tasks)

    for item, response in zip(request.items, results):
        await save_arbitration(item.llm_output, item.original_prompt, response)
        log_arbitration(response)

    return BatchArbitrateResponse(results=results)


@app.get("/v1/arbitrations/{arbitration_id}")
async def get_arbitration_by_id(arbitration_id: str):
    result = await get_arbitration(arbitration_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Arbitration not found")
    return result


@app.get("/v1/analytics")
async def analytics():
    return await get_analytics()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/metrics")
async def metrics():
    payload, content_type = metrics_payload()
    return Response(content=payload, media_type=content_type)
