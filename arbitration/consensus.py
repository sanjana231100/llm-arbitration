from .schemas import (
    ArbitrationVerdict,
    ConfidenceLevel,
    ConfirmedIssue,
    CriticReport,
    CriticVerdict,
)

PASS_THRESHOLD = 6


def critic_reports(state) -> list[CriticReport]:
    return [
        state["factual_report"],
        state["logical_report"],
        state["completeness_report"],
    ]


def critics_agree(reports: list[CriticReport]) -> bool:
    """Critics agree when every report has the same pass/fail verdict."""
    if len(reports) != 3 or any(report is None for report in reports):
        return False
    verdicts = {report.verdict for report in reports}
    return len(verdicts) == 1


def median_score(reports: list[CriticReport]) -> int:
    scores = sorted(report.score for report in reports)
    return scores[len(scores) // 2]


def agreed_score(reports: list[CriticReport]) -> int:
    """Median critic score, kept on the same side of the pass threshold as the agreed verdict."""
    score = median_score(reports)
    agreed_fail = reports[0].verdict == CriticVerdict.fail
    if agreed_fail and score >= PASS_THRESHOLD:
        return PASS_THRESHOLD - 1
    if (not agreed_fail) and score < PASS_THRESHOLD:
        return PASS_THRESHOLD
    return score


def consensus_verdict(reports: list[CriticReport]) -> ArbitrationVerdict:
    if not critics_agree(reports):
        raise ValueError("consensus verdict requires unanimous critic verdicts")

    agreed = reports[0].verdict
    score = agreed_score(reports)
    confirmed: list[ConfirmedIssue] = []
    for report in reports:
        for flag in report.flags:
            confirmed.append(
                ConfirmedIssue(
                    quote=flag.quote,
                    issue=flag.issue,
                    severity=flag.severity,
                    evidence=flag.evidence,
                    flagged_by=[report.critic_name],
                )
            )

    return ArbitrationVerdict(
        overall_score=score,
        confidence=ConfidenceLevel.high,
        confirmed_issues=confirmed,
        dismissed_flags=[],
        summary=(
            f"All three critics returned {agreed.value}. "
            f"The agreed score is {score}, the median of the critic scores."
        ),
    )
