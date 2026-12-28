from eval.load_test import (
    clamp_concurrency,
    format_report,
    parse_prometheus_samples,
    percentile,
    summarize_run,
    token_report,
)


METRICS_WITH_TOKENS = """
# HELP arbitration_llm_tokens_total Tokens reported by the model backend, when usage is present.
# TYPE arbitration_llm_tokens_total counter
arbitration_llm_tokens_total{adjudication_mode="always",critic="factual",kind="total"} 100
arbitration_llm_tokens_total{adjudication_mode="always",critic="logical",kind="total"} 80
arbitration_llm_calls_total{adjudication_mode="always",critic="factual",status="ok"} 2
arbitration_llm_calls_total{adjudication_mode="always",critic="logical",status="ok"} 2
"""

METRICS_WITHOUT_TOKENS = """
# HELP arbitration_llm_tokens_unavailable_total Calls that finished without token usage from the backend.
# TYPE arbitration_llm_tokens_unavailable_total counter
arbitration_llm_tokens_unavailable_total{adjudication_mode="always",critic="factual"} 2
arbitration_llm_calls_total{adjudication_mode="always",critic="factual",status="ok"} 2
"""


def test_percentile_matches_known_ranks():
    values = [0.10, 0.20, 0.30, 0.40, 0.50]
    assert percentile(values, 50) == 0.30
    assert percentile([], 95) is None
    assert percentile([1.5], 99) == 1.5


def test_clamp_concurrency_accepts_the_allowed_range():
    assert clamp_concurrency(10) == 10
    assert clamp_concurrency(50) == 50


def test_clamp_concurrency_rejects_out_of_range():
    try:
        clamp_concurrency(9)
        raise AssertionError("expected SystemExit")
    except SystemExit as exc:
        assert "10" in str(exc)


def test_token_report_reads_mock_usage():
    report = token_report(METRICS_WITH_TOKENS, "always")
    assert report["available"] is True
    assert report["total_tokens"] == 180
    assert report["llm_calls"] == 4


def test_token_report_says_when_usage_is_missing():
    report = token_report(METRICS_WITHOUT_TOKENS, "always")
    assert report["available"] is False
    assert report["total_tokens"] is None
    assert "not available" in report["note"]


def test_token_report_says_when_metrics_are_absent():
    report = token_report("", None)
    assert report["available"] is False
    assert "not available" in report["note"]


def test_parse_prometheus_samples_reads_labels():
    samples = parse_prometheus_samples(METRICS_WITH_TOKENS, "arbitration_llm_tokens_total")
    assert len(samples) == 2
    assert samples[0][0]["critic"] == "factual"


def test_format_report_labels_the_backend_as_mocked():
    row = summarize_run(
        latencies=[0.01, 0.02, 0.03],
        statuses=[200, 200, 200],
        errors=[],
        timeouts=0,
        elapsed_s=0.03,
        concurrency=10,
        adjudication_mode="always",
        metrics_text=METRICS_WITH_TOKENS,
        backend="mocked",
    )
    text = format_report([row])
    assert "mocked critic backend" in text
    assert "180 mock tokens" in text
    assert row["requests_per_second"] == 100
    assert row["error_rate"] == 0
