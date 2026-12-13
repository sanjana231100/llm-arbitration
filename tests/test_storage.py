import asyncio

import aiosqlite

from arbitration.config import Settings
from arbitration.schemas import ConfirmedIssue, DismissedFlag, Severity
from arbitration.storage import get_analytics, get_arbitration, init_db, save_arbitration

from tests.conftest import make_response


def _use(monkeypatch, path):
    settings = Settings(
        groq_api_key="",
        anthropic_api_key="",
        wandb_api_key="",
        sqlite_path=str(path),
    )
    monkeypatch.setattr("arbitration.storage.get_settings", lambda: settings)
    return settings


def _run(coro):
    return asyncio.run(coro)


def test_roundtrip_and_idempotent_init(tmp_path, monkeypatch):
    path = tmp_path / "audit.db"
    _use(monkeypatch, path)
    _run(init_db())
    _run(init_db())

    response = make_response(arbitration_id="saved-1", score=4)
    response.verdict.confirmed_issues = [
        ConfirmedIssue(
            quote="Berlin",
            issue="Wrong capital",
            severity=Severity.high,
            evidence="Paris",
            flagged_by=["Factual Accuracy Critic"],
        )
    ]
    response.verdict.dismissed_flags = [
        DismissedFlag(
            quote="village",
            issue="tone",
            flagged_by="Completeness Critic",
            dismissal_reason="not material",
        )
    ]
    _run(
        save_arbitration(
            "The capital of France is Berlin.",
            "Name the capital.",
            response,
        )
    )

    loaded = _run(get_arbitration("saved-1"))
    assert loaded["arbitration_id"] == "saved-1"
    assert loaded["verdict"]["overall_score"] == 4
    assert loaded["verdict"]["confirmed_issues"][0]["quote"] == "Berlin"
    assert loaded["disagreements"][0]["delta"] == 4

    async def columns():
        async with aiosqlite.connect(path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                """
                SELECT llm_output, original_prompt, overall_score, confidence,
                       confirmed_issue_count, dismissed_flag_count, disagreement_count
                FROM arbitrations WHERE id = ?
                """,
                ("saved-1",),
            ) as cursor:
                return await cursor.fetchone()

    row = _run(columns())
    assert row["llm_output"] == "The capital of France is Berlin."
    assert row["original_prompt"] == "Name the capital."
    assert row["overall_score"] == 4
    assert row["confidence"] == "high"
    assert row["confirmed_issue_count"] == 1
    assert row["dismissed_flag_count"] == 1
    assert row["disagreement_count"] == 1


def test_missing_arbitration_is_none(tmp_path, monkeypatch):
    _use(monkeypatch, tmp_path / "audit.db")
    _run(init_db())
    assert _run(get_arbitration("nope")) is None


def test_empty_analytics(tmp_path, monkeypatch):
    _use(monkeypatch, tmp_path / "audit.db")
    _run(init_db())
    assert _run(get_analytics()) == {
        "total_arbitrations": 0,
        "average_overall_score": 0,
        "confidence_distribution": {},
        "average_disagreements_per_arbitration": 0,
    }


def test_analytics_aggregates(tmp_path, monkeypatch):
    _use(monkeypatch, tmp_path / "audit.db")
    _run(init_db())
    first = make_response("a", score=8, disagreements=[])
    second = make_response("b", score=9)
    _run(save_arbitration("output one is long", None, first))
    _run(save_arbitration("output two is long", "prompt", second))

    stats = _run(get_analytics())
    assert stats["total_arbitrations"] == 2
    assert stats["average_overall_score"] == 8.5
    assert stats["confidence_distribution"] == {"high": 2}
    assert stats["average_disagreements_per_arbitration"] == 0.5

    async def prompt():
        async with aiosqlite.connect(tmp_path / "audit.db") as db:
            async with db.execute(
                "SELECT original_prompt FROM arbitrations WHERE id = 'a'"
            ) as cursor:
                return await cursor.fetchone()

    assert _run(prompt())[0] is None
