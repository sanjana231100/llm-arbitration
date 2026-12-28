import uuid
from langgraph.graph import StateGraph, END
from .state import ArbitrationState
from .schemas import CriticReport, CriticVerdict, Disagreement
from .critics.factual import run_factual_critic
from .critics.logical import run_logical_critic
from .critics.completeness import run_completeness_critic
from .adjudicator import run_adjudicator
from .audit import (
    ESCALATION_ALWAYS,
    ESCALATION_DISAGREEMENT,
    ESCALATION_UNANIMOUS_AUDIT,
    resolve_unanimous_audit_rate,
    should_audit_unanimous,
)
from .config import get_settings
from .consensus import (
    PASS_THRESHOLD,
    consensus_verdict,
    critic_reports,
    critics_agree,
)
from .observability import bind_trace

ADJUDICATION_ALWAYS = "always"
ADJUDICATION_ON_DISAGREEMENT = "on_disagreement"
ADJUDICATION_MODES = (ADJUDICATION_ALWAYS, ADJUDICATION_ON_DISAGREEMENT)


def resolve_adjudication_mode(mode: str | None = None) -> str:
    resolved = mode if mode is not None else get_settings().adjudication_mode
    if resolved not in ADJUDICATION_MODES:
        raise ValueError(
            f"adjudication_mode must be one of {ADJUDICATION_MODES}, got {resolved!r}"
        )
    return resolved


def _run_factual(state: ArbitrationState) -> dict:
    with bind_trace(state.get("trace_id")):
        report = run_factual_critic(
            state["llm_output"],
            state.get("original_prompt"),
        )
        report.critic_name = "Factual Accuracy Critic"
        return {"factual_report": report}


def _run_logical(state: ArbitrationState) -> dict:
    with bind_trace(state.get("trace_id")):
        report = run_logical_critic(
            state["llm_output"],
            state.get("original_prompt"),
        )
        report.critic_name = "Logical Consistency Critic"
        return {"logical_report": report}


def _run_completeness(state: ArbitrationState) -> dict:
    with bind_trace(state.get("trace_id")):
        report = run_completeness_critic(
            state["llm_output"],
            state.get("original_prompt"),
        )
        report.critic_name = "Completeness Critic"
        return {"completeness_report": report}


def _detect_disagreements(state: ArbitrationState) -> dict:
    settings = get_settings()
    threshold = settings.disagreement_threshold

    reports: list[tuple[str, CriticReport]] = [
        ("Factual Accuracy Critic", state["factual_report"]),
        ("Logical Consistency Critic", state["logical_report"]),
        ("Completeness Critic", state["completeness_report"]),
    ]

    disagreements: list[Disagreement] = []

    for i in range(len(reports)):
        for j in range(i + 1, len(reports)):
            name_a, report_a = reports[i]
            name_b, report_b = reports[j]
            delta = abs(report_a.score - report_b.score)

            if delta >= threshold:
                disagreements.append(
                    Disagreement(
                        critic_a=name_a,
                        critic_b=name_b,
                        score_a=report_a.score,
                        score_b=report_b.score,
                        delta=delta,
                        description=(
                            f"{name_a} scored {report_a.score} but "
                            f"{name_b} scored {report_b.score} "
                            f"(delta={delta})"
                        ),
                    )
                )

    escalated, reason = decide_adjudication(state)
    return {
        "disagreements": disagreements,
        "arbitration_id": str(uuid.uuid4()),
        "escalated": escalated,
        "escalation_reason": reason,
    }


def decide_adjudication(state: ArbitrationState) -> tuple[bool, str | None]:
    """Choose whether the adjudicator runs, and why."""
    mode = resolve_adjudication_mode(state.get("adjudication_mode"))
    reports = critic_reports(state)
    if mode == ADJUDICATION_ALWAYS:
        return True, ESCALATION_ALWAYS
    if not critics_agree(reports):
        return True, ESCALATION_DISAGREEMENT
    rate = resolve_unanimous_audit_rate(state.get("unanimous_audit_rate"))
    if should_audit_unanimous(rate):
        return True, ESCALATION_UNANIMOUS_AUDIT
    return False, None


def _route_after_critics(state: ArbitrationState) -> str:
    if state.get("escalated") is False:
        return "consensus"
    if state.get("escalated") is True:
        return "adjudicator"
    escalated, _reason = decide_adjudication(state)
    return "adjudicator" if escalated else "consensus"


def _unanimous_override(state: ArbitrationState, verdict) -> bool:
    reports = critic_reports(state)
    if not critics_agree(reports):
        return False
    critic_fail = reports[0].verdict == CriticVerdict.fail
    adjudicator_fail = verdict.overall_score < PASS_THRESHOLD
    return critic_fail != adjudicator_fail


def _run_adjudicator(state: ArbitrationState) -> dict:
    with bind_trace(state.get("trace_id")):
        verdict = run_adjudicator(
            llm_output=state["llm_output"],
            factual_report=state["factual_report"],
            logical_report=state["logical_report"],
            completeness_report=state["completeness_report"],
            disagreements=state["disagreements"],
            original_prompt=state.get("original_prompt"),
        )
        return {
            "verdict": verdict,
            "escalated": True,
            "escalation_reason": state.get("escalation_reason"),
            "unanimous_override": _unanimous_override(state, verdict),
        }


def _run_consensus(state: ArbitrationState) -> dict:
    return {
        "verdict": consensus_verdict(critic_reports(state)),
        "escalated": False,
        "escalation_reason": None,
        "unanimous_override": False,
    }


def build_graph():
    graph = StateGraph(ArbitrationState)

    graph.add_node("factual_critic", _run_factual)
    graph.add_node("logical_critic", _run_logical)
    graph.add_node("completeness_critic", _run_completeness)
    graph.add_node("detect_disagreements", _detect_disagreements)
    graph.add_node("adjudicator", _run_adjudicator)
    graph.add_node("consensus", _run_consensus)

    graph.add_edge("__start__", "factual_critic")
    graph.add_edge("__start__", "logical_critic")
    graph.add_edge("__start__", "completeness_critic")

    graph.add_edge("factual_critic", "detect_disagreements")
    graph.add_edge("logical_critic", "detect_disagreements")
    graph.add_edge("completeness_critic", "detect_disagreements")

    graph.add_conditional_edges(
        "detect_disagreements",
        _route_after_critics,
        {"adjudicator": "adjudicator", "consensus": "consensus"},
    )
    graph.add_edge("adjudicator", END)
    graph.add_edge("consensus", END)

    return graph.compile()


arbitration_graph = build_graph()
