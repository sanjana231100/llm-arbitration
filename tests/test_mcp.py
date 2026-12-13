import asyncio

import httpx
import pytest

from mcp_server.server import call_tool, list_tools


def _run(coro):
    return asyncio.run(coro)


def test_tool_definition():
    tools = _run(list_tools())
    assert [tool.name for tool in tools] == ["arbitrate_text"]
    schema = tools[0].inputSchema
    assert schema["type"] == "object"
    assert schema["required"] == ["llm_output"]
    assert set(schema["properties"]) == {"llm_output", "original_prompt"}
    assert "three specialist critic" in tools[0].description


@pytest.mark.parametrize("arguments", [{"llm_output": "   "}, {}, {"llm_output": ""}])
def test_empty_output(arguments):
    result = _run(call_tool("arbitrate_text", arguments))
    assert result[0].type == "text"
    assert "llm_output cannot be empty" in result[0].text


def test_unknown_tool():
    with pytest.raises(ValueError, match="Unknown tool"):
        _run(call_tool("grade_text", {"llm_output": "hello world"}))


class _Client:
    def __init__(self, *args, **kwargs):
        self.timeout = kwargs.get("timeout")
        self.posts = []
        self.post_error = None
        self.payload = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, json):
        self.posts.append((url, json))
        if self.post_error:
            raise self.post_error
        return _Response(self.payload)


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def _install(monkeypatch, payload=None, error=None):
    created = {}

    def factory(*args, **kwargs):
        client = _Client(*args, **kwargs)
        client.payload = payload
        client.post_error = error
        created["client"] = client
        return client

    monkeypatch.setattr("mcp_server.server.httpx.AsyncClient", factory)
    return created


def _verdict_payload():
    return {
        "arbitration_id": "abc-123",
        "verdict": {
            "overall_score": 4,
            "confidence": "low",
            "summary": "The capital is wrong.",
            "confirmed_issues": [
                {
                    "quote": "Berlin",
                    "issue": "Wrong capital",
                    "severity": "high",
                    "evidence": "Paris is the capital.",
                    "flagged_by": ["Factual Accuracy Critic"],
                }
            ],
            "dismissed_flags": [
                {
                    "quote": "small village",
                    "issue": "tone",
                    "flagged_by": "Completeness Critic",
                    "dismissal_reason": "Not a coverage gap.",
                }
            ],
        },
        "critic_reports": [
            {
                "critic_name": "Factual Accuracy Critic",
                "score": 2,
                "verdict": "fail",
                "flags": [],
                "reasoning": "no",
            },
            {
                "critic_name": "Logical Consistency Critic",
                "score": 8,
                "verdict": "pass",
                "flags": [],
                "reasoning": "ok",
            },
            {
                "critic_name": "Completeness Critic",
                "score": 7,
                "verdict": "pass",
                "flags": [],
                "reasoning": "ok",
            },
        ],
        "disagreements": [
            {
                "description": "Factual Accuracy Critic scored 2 but Logical Consistency Critic scored 8 (delta=6)"
            }
        ],
    }


def test_formats_verdict_from_api(monkeypatch):
    created = _install(monkeypatch, payload=_verdict_payload())
    result = _run(
        call_tool(
            "arbitrate_text",
            {
                "llm_output": "The capital of France is Berlin.",
                "original_prompt": "Name the capital.",
            },
        )
    )
    text = result[0].text
    client = created["client"]
    assert client.timeout == 120
    assert client.posts == [
        (
            "http://localhost:8000/v1/arbitrate",
            {
                "llm_output": "The capital of France is Berlin.",
                "original_prompt": "Name the capital.",
            },
        )
    ]
    assert "ID: abc-123" in text
    assert "Overall score: 4/10" in text
    assert "Confidence: LOW" in text
    assert "The capital is wrong." in text
    assert '[HIGH] Wrong capital' in text
    assert 'Quote: "Berlin"' in text
    assert "Flagged by: Factual Accuracy Critic" in text
    assert 'Completeness Critic flagged: "small village"' in text
    assert "Dismissed: Not a coverage gap." in text
    assert "delta=6" in text
    assert "Factual Accuracy Critic: 2/10 (FAIL)" in text
    assert "Logical Consistency Critic: 8/10 (PASS)" in text


def test_omits_empty_sections_and_optional_prompt(monkeypatch):
    payload = _verdict_payload()
    payload["verdict"]["confirmed_issues"] = []
    payload["verdict"]["dismissed_flags"] = []
    payload["disagreements"] = []
    created = _install(monkeypatch, payload=payload)
    result = _run(call_tool("arbitrate_text", {"llm_output": "Paris is the capital of France."}))
    text = result[0].text
    assert created["client"].posts[0][1] == {"llm_output": "Paris is the capital of France."}
    assert "CONFIRMED ISSUES" not in text
    assert "DISMISSED FLAGS" not in text
    assert "CRITIC DISAGREEMENTS" not in text
    assert "CRITIC SCORES" in text


def test_connect_error(monkeypatch):
    _install(monkeypatch, error=httpx.ConnectError("refused"))
    result = _run(call_tool("arbitrate_text", {"llm_output": "Paris is the capital of France."}))
    assert "Could not connect to the arbitration API" in result[0].text
    assert "http://localhost:8000" in result[0].text


def test_api_error(monkeypatch):
    _install(monkeypatch, error=RuntimeError("boom"))
    result = _run(call_tool("arbitrate_text", {"llm_output": "Paris is the capital of France."}))
    assert result[0].text.startswith("Error calling arbitration API:")
    assert "boom" in result[0].text
