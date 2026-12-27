"""
Offline bootstrap confidence intervals and calibration analysis.

Reads the saved 50-case labels and a finished benchmark run. Does not call any
LLM. A case is labeled fail when the dataset label is "fail". The adjudicator
and the single judge predict fail when the recorded score is below 6. Each
critic predicts fail when its recorded verdict is "fail". Critic majority
predicts fail when at least two critics say fail.

Bootstrap intervals use 10,000 resamples of the 50 cases with replacement and
seed 7. After sorting the resampled statistics, the 95% interval is the values
at index int(0.025 * 10000) and int(0.975 * 10000). Paired differences reuse
the same resampled case indices for both methods.

McNemar's test is the two-sided exact binomial test on the discordant pairs.

Escalate-only-on-disagreement is scored from the same saved critic reports
and adjudicator scores. Critics agree when all three recorded pass/fail
verdicts are the same. On agreement, the mode uses that agreed verdict and
skips the adjudicator. On disagreement, it uses the recorded adjudicator
score. The saved run recorded tokens, latency, and LLM calls for the full
always-on pipeline. It did not record per-call tokens or latency, so those
quantities cannot be recomputed for the skip path.

A unanimous audit slice can send a random fraction of the agreement cases
to the recorded adjudicator. Replay walks the 50 cases in dataset order and
draws from random.Random(audit_seed) only on unanimous cases when the rate
is strictly between 0 and 1. The default audit seed is 7.

Calibration:
  Scores are integers from 1 to 10. They measure answer quality, not the
  probability that the pass/fail decision is correct. The adjudicator
  confidence field is categorical (low, medium, high). Neither field is a
  probability, so probability ECE is not computed for those outputs.

  Critic majority does have a recorded vote share: (critics saying fail) / 3.
  That share is treated as P(fail). The predicted class is fail when the share
  is at least 2/3. Confidence in the predicted class is the share if the
  prediction is fail, otherwise 1 minus the share. ECE uses one bin per
  distinct confidence value:

      ECE = sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)|

  where acc is the fraction of correct pass/fail decisions in the bin and
  conf is the mean predicted-class confidence in the bin.

Run from the project root:

    python eval/analyze_uncertainty.py
    python eval/analyze_uncertainty.py --run eval/results/arbitration_run_20261205_201816
"""

import argparse
import json
import math
import os
import random
import statistics
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES_PATH = os.path.join(ROOT, "eval", "benchmark_cases.json")
DEFAULT_RUN = os.path.join(ROOT, "eval", "results", "arbitration_run_20261205_201816")
PASS_THRESHOLD = 6
N_BOOT = 10000
SEED = 7
AUDIT_SEED = 7
DEFAULT_AUDIT_RATES = (0.0, 0.1, 0.2)
CRITIC_KEYS = (
    ("factual_critic", "Factual Accuracy Critic"),
    ("logical_critic", "Logical Consistency Critic"),
    ("completeness_critic", "Completeness Critic"),
)


def load_cases(path=CASES_PATH):
    with open(path) as f:
        return json.load(f)["cases"]


def load_progress(run_dir):
    path = os.path.join(run_dir, "progress.jsonl")
    done = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                done[(row["id"], row["system"])] = row["result"]
    return done


def percentile_interval(sorted_stats, n_boot=N_BOOT, alpha=0.05):
    lo = sorted_stats[int((alpha / 2) * n_boot)]
    hi = sorted_stats[int((1 - alpha / 2) * n_boot)]
    return lo, hi


def bootstrap_indices(n, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]


def accuracy(correct):
    return sum(correct) / len(correct)


def bootstrap_accuracy_ci(correct, indices=None, n_boot=N_BOOT, seed=SEED):
    n = len(correct)
    if indices is None:
        indices = bootstrap_indices(n, n_boot=n_boot, seed=seed)
    stats = sorted(sum(correct[i] for i in sample) / n for sample in indices)
    lo, hi = percentile_interval(stats, n_boot=len(indices))
    return {
        "accuracy": accuracy(correct),
        "n_correct": int(sum(correct)),
        "n": n,
        "ci95": [lo, hi],
    }


def paired_bootstrap_diff_ci(correct_a, correct_b, indices=None, n_boot=N_BOOT, seed=SEED):
    if len(correct_a) != len(correct_b):
        raise ValueError("paired inputs must have the same length")
    n = len(correct_a)
    if indices is None:
        indices = bootstrap_indices(n, n_boot=n_boot, seed=seed)
    diffs = []
    for sample in indices:
        acc_a = sum(correct_a[i] for i in sample) / n
        acc_b = sum(correct_b[i] for i in sample) / n
        diffs.append(acc_a - acc_b)
    diffs.sort()
    lo, hi = percentile_interval(diffs, n_boot=len(indices))
    return {
        "delta": accuracy(correct_a) - accuracy(correct_b),
        "ci95": [lo, hi],
        "a_right_b_wrong": sum(1 for x, y in zip(correct_a, correct_b) if x and not y),
        "b_right_a_wrong": sum(1 for x, y in zip(correct_a, correct_b) if y and not x),
    }


def mcnemar_exact(correct_a, correct_b):
    """Two-sided exact McNemar p-value from paired 0/1 correctness vectors."""
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        p = min(1.0, 2.0 * tail)
    return {"a_right_b_wrong": b, "b_right_a_wrong": c, "p_value": p}


def expected_calibration_error(confidences, correct, n_bins=None):
    """
    ECE for probability-like confidences in [0, 1].

    If n_bins is None, each distinct confidence is its own bin. Otherwise the
    unit interval is split into n_bins equal-width bins, and the last bin
    includes 1.0.
    """
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")
    if not confidences:
        raise ValueError("need at least one case")
    for conf in confidences:
        if conf < 0.0 or conf > 1.0:
            raise ValueError("confidence must be in [0, 1]")

    bins = defaultdict(list)
    if n_bins is None:
        for conf, hit in zip(confidences, correct):
            bins[conf].append((conf, hit))
    else:
        if n_bins < 1:
            raise ValueError("n_bins must be at least 1")
        for conf, hit in zip(confidences, correct):
            idx = n_bins - 1 if conf == 1.0 else min(n_bins - 1, int(conf * n_bins))
            bins[idx].append((conf, hit))

    n = len(confidences)
    rows = []
    ece = 0.0
    for key in sorted(bins, key=lambda k: (isinstance(k, float), k)):
        items = bins[key]
        acc = sum(hit for _, hit in items) / len(items)
        mean_conf = sum(conf for conf, _ in items) / len(items)
        gap = abs(acc - mean_conf)
        ece += (len(items) / n) * gap
        rows.append({
            "bin": key,
            "n": len(items),
            "accuracy": acc,
            "mean_confidence": mean_conf,
            "gap": gap,
        })
    return {"ece": ece, "bins": rows, "n": n}


def score_reliability(scores, predicted_fail, labels_fail):
    """Reliability table with one bin per integer score."""
    by_score = defaultdict(list)
    for score, pred, label in zip(scores, predicted_fail, labels_fail):
        by_score[score].append((pred, label))
    rows = []
    for score in range(1, 11):
        items = by_score.get(score, [])
        if not items:
            rows.append({
                "score": score,
                "n": 0,
                "predicted_fail": 0,
                "label_fail": 0,
                "n_correct": 0,
                "accuracy": None,
            })
            continue
        n_correct = sum(int(pred == label) for pred, label in items)
        rows.append({
            "score": score,
            "n": len(items),
            "predicted_fail": sum(int(pred) for pred, _ in items),
            "label_fail": sum(int(label) for _, label in items),
            "n_correct": n_correct,
            "accuracy": n_correct / len(items),
        })
    return rows


def confidence_reliability(levels, correct):
    order = ("low", "medium", "high")
    by_level = {level: [] for level in order}
    for level, hit in zip(levels, correct):
        if level not in by_level:
            raise ValueError(f"unknown confidence level: {level}")
        by_level[level].append(hit)
    rows = []
    for level in order:
        items = by_level[level]
        n_correct = int(sum(items))
        rows.append({
            "confidence": level,
            "n": len(items),
            "n_correct": n_correct,
            "accuracy": (n_correct / len(items)) if items else None,
        })
    return rows


def _critic_map(result):
    return {c["name"]: c for c in result["critics"]}


def resolve_audit_rate(rate):
    try:
        value = float(rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"unanimous_audit_rate must be a float in [0.0, 1.0], got {rate!r}"
        ) from exc
    if value != value or value < 0.0 or value > 1.0:
        raise ValueError(f"unanimous_audit_rate must be in [0.0, 1.0], got {rate!r}")
    return value


def replay_unanimous_audit(rows, rate, seed=AUDIT_SEED):
    """Replay escalate-only routing with a unanimous audit slice on saved rows."""
    rate = resolve_audit_rate(rate)
    rng = random.Random(seed)
    decisions = []
    audited_ids = []
    disagreement_ids = []
    unanimous_override_ids = []
    calls = []
    correct = []

    for row in rows:
        agreed_fail = next(iter(row["critic_fail"].values()))
        if not row["critics_agree"]:
            reason = "disagreement"
            pred_fail = row["adjudicator_fail"]
            n_calls = 4
            disagreement_ids.append(row["id"])
        else:
            if rate <= 0.0:
                audit = False
            elif rate >= 1.0:
                audit = True
            else:
                audit = rng.random() < rate
            if audit:
                reason = "unanimous_audit"
                pred_fail = row["adjudicator_fail"]
                n_calls = 4
                audited_ids.append(row["id"])
                if pred_fail != agreed_fail:
                    unanimous_override_ids.append(row["id"])
            else:
                reason = None
                pred_fail = agreed_fail
                n_calls = 3
        hit = int(pred_fail == row["label_fail"])
        decisions.append({
            "id": row["id"],
            "escalation_reason": reason,
            "pred_fail": pred_fail,
            "calls": n_calls,
            "correct": hit,
        })
        calls.append(n_calls)
        correct.append(hit)

    n = len(rows)
    n_audited = len(audited_ids)
    return {
        "unanimous_audit_rate": rate,
        "audit_seed": seed,
        "n_cases": n,
        "n_unanimous": sum(1 for row in rows if row["critics_agree"]),
        "n_disagreement": len(disagreement_ids),
        "n_audited": n_audited,
        "audited_ids": audited_ids,
        "n_unanimous_overrides": len(unanimous_override_ids),
        "unanimous_override_ids": unanimous_override_ids,
        "n_correct": int(sum(correct)),
        "accuracy": (sum(correct) / n) if n else None,
        "llm_calls_total": sum(calls),
        "llm_calls_per_case": (sum(calls) / n) if n else None,
        "decisions": decisions,
    }


def collect_cases(cases, done):
    rows = []
    for case in cases:
        arb = done.get((case["id"], "arbitration"))
        judge = done.get((case["id"], "single_judge"))
        if arb is None or judge is None:
            raise ValueError(f"missing saved outputs for {case['id']}")
        critics = _critic_map(arb)
        critic_fail = {}
        critic_score = {}
        for key, name in CRITIC_KEYS:
            if name not in critics:
                raise ValueError(f"missing {name} on {case['id']}")
            critic_fail[key] = critics[name]["verdict"] == "fail"
            critic_score[key] = critics[name]["score"]
        n_fail_votes = sum(critic_fail.values())
        label_fail = case["label"] == "fail"
        rows.append({
            "id": case["id"],
            "category": case["category"],
            "label_fail": label_fail,
            "adjudicator_score": arb["score"],
            "adjudicator_confidence": arb["confidence"],
            "adjudicator_fail": arb["score"] < PASS_THRESHOLD,
            "single_judge_score": judge["score"],
            "single_judge_fail": judge["score"] < PASS_THRESHOLD,
            "critic_fail": critic_fail,
            "critic_score": critic_score,
            "majority_fail": n_fail_votes >= 2,
            "majority_fail_votes": n_fail_votes,
            "majority_fail_share": n_fail_votes / 3.0,
            "critics_agree": len(set(critic_fail.values())) == 1,
            "score_gap_disagreements": arb["disagreements"],
            "arbitration_latency_s": arb["latency_s"],
            "arbitration_tokens": arb["usage"]["prompt"] + arb["usage"]["completion"],
            "arbitration_calls": arb["usage"]["calls"],
            "single_judge_latency_s": judge["latency_s"],
            "single_judge_tokens": judge["usage"]["prompt"] + judge["usage"]["completion"],
            "single_judge_calls": judge["usage"]["calls"],
        })
        row = rows[-1]
        if row["critics_agree"]:
            row["escalate_only_fail"] = next(iter(critic_fail.values()))
            row["escalate_only_calls"] = 3
        else:
            row["escalate_only_fail"] = row["adjudicator_fail"]
            row["escalate_only_calls"] = 4
    return rows


def _correct(rows, pred_key):
    return [int(row[pred_key] == row["label_fail"]) for row in rows]


def _correct_critic(rows, key):
    return [int(row["critic_fail"][key] == row["label_fail"]) for row in rows]


def analyze(cases, done, n_boot=N_BOOT, seed=SEED, audit_rates=DEFAULT_AUDIT_RATES, audit_seed=AUDIT_SEED):
    rows = collect_cases(cases, done)
    n = len(rows)
    indices = bootstrap_indices(n, n_boot=n_boot, seed=seed)
    labels_fail = [row["label_fail"] for row in rows]

    methods = {
        "adjudicator": _correct(rows, "adjudicator_fail"),
        "single_judge": _correct(rows, "single_judge_fail"),
        "critic_majority": _correct(rows, "majority_fail"),
        "escalate_only": _correct(rows, "escalate_only_fail"),
        "factual_critic": _correct_critic(rows, "factual_critic"),
        "logical_critic": _correct_critic(rows, "logical_critic"),
        "completeness_critic": _correct_critic(rows, "completeness_critic"),
    }

    accuracy_cis = {
        name: bootstrap_accuracy_ci(correct, indices=indices)
        for name, correct in methods.items()
    }

    pairs = (
        ("adjudicator", "critic_majority"),
        ("adjudicator", "single_judge"),
        ("adjudicator", "factual_critic"),
        ("adjudicator", "logical_critic"),
        ("adjudicator", "completeness_critic"),
        ("single_judge", "critic_majority"),
        ("escalate_only", "adjudicator"),
        ("escalate_only", "single_judge"),
        ("escalate_only", "critic_majority"),
    )
    comparisons = {}
    for a, b in pairs:
        diff = paired_bootstrap_diff_ci(methods[a], methods[b], indices=indices)
        test = mcnemar_exact(methods[a], methods[b])
        comparisons[f"{a}_minus_{b}"] = {**diff, "mcnemar": test}

    labels = labels_fail
    calibration = {
        "probability_ece_applicable": {
            "adjudicator_score": False,
            "adjudicator_confidence": False,
            "single_judge_score": False,
            "factual_critic": False,
            "logical_critic": False,
            "completeness_critic": False,
            "critic_majority_vote_share": True,
        },
        "notes": {
            "scores": (
                "Scores are integers from 1 to 10 for answer quality. They are "
                "not probabilities that the pass/fail decision is correct, so "
                "probability ECE is not computed from scores."
            ),
            "adjudicator_confidence": (
                "Adjudicator confidence is categorical (low, medium, high), not "
                "a probability. The table reports accuracy within each recorded "
                "level. Probability ECE is not computed from this field."
            ),
            "critics": (
                "Critics record a 1-10 score and a pass/fail verdict. Neither "
                "is a probability. Individual-critic ECE is not computed."
            ),
            "critic_majority": (
                "Majority ECE uses the recorded fail-vote share k/3 as P(fail). "
                "Predicted-class confidence is 2/3 when the vote is 2-1 and 1 "
                "when the vote is 3-0. Bins are those distinct confidence values."
            ),
        },
        "score_reliability": {
            "adjudicator": score_reliability(
                [row["adjudicator_score"] for row in rows],
                [row["adjudicator_fail"] for row in rows],
                labels,
            ),
            "single_judge": score_reliability(
                [row["single_judge_score"] for row in rows],
                [row["single_judge_fail"] for row in rows],
                labels,
            ),
            "factual_critic": score_reliability(
                [row["critic_score"]["factual_critic"] for row in rows],
                [row["critic_fail"]["factual_critic"] for row in rows],
                labels,
            ),
            "logical_critic": score_reliability(
                [row["critic_score"]["logical_critic"] for row in rows],
                [row["critic_fail"]["logical_critic"] for row in rows],
                labels,
            ),
            "completeness_critic": score_reliability(
                [row["critic_score"]["completeness_critic"] for row in rows],
                [row["critic_fail"]["completeness_critic"] for row in rows],
                labels,
            ),
        },
        "adjudicator_confidence_reliability": confidence_reliability(
            [row["adjudicator_confidence"] for row in rows],
            methods["adjudicator"],
        ),
    }

    majority_conf = []
    majority_correct = methods["critic_majority"]
    for row in rows:
        # Use vote counts so 2/3 and 1 - 1/3 land in the same bin.
        votes = row["majority_fail_votes"]
        predicted_votes = votes if row["majority_fail"] else 3 - votes
        majority_conf.append(predicted_votes / 3.0)
    calibration["critic_majority_ece"] = expected_calibration_error(
        majority_conf, majority_correct, n_bins=None
    )

    return {
        "n_cases": n,
        "n_boot": n_boot,
        "seed": seed,
        "pass_threshold": PASS_THRESHOLD,
        "accuracy": accuracy_cis,
        "comparisons": comparisons,
        "calibration": calibration,
        "escalation": escalation_summary(rows),
        "unanimous_audit": [
            replay_unanimous_audit(rows, rate, seed=audit_seed)
            for rate in audit_rates
        ],
    }


def _mean(values):
    values = list(values)
    return sum(values) / len(values)


def _median(values):
    return statistics.median(values)


def _p95(values):
    ordered = sorted(values)
    return ordered[int(0.95 * (len(ordered) - 1))]


def _subset_cost(rows):
    if not rows:
        return None
    tokens = [row["arbitration_tokens"] for row in rows]
    latency = [row["arbitration_latency_s"] for row in rows]
    calls = [row["arbitration_calls"] for row in rows]
    return {
        "n": len(rows),
        "tokens_per_case_mean": _mean(tokens),
        "latency_p50_s": _median(latency),
        "latency_p95_s": _p95(latency),
        "llm_calls_per_case_mean": _mean(calls),
    }


def escalation_summary(rows):
    agreed = [row for row in rows if row["critics_agree"]]
    escalated = [row for row in rows if not row["critics_agree"]]
    arb_tokens = [row["arbitration_tokens"] for row in rows]
    arb_latency = [row["arbitration_latency_s"] for row in rows]
    judge_tokens = [row["single_judge_tokens"] for row in rows]
    judge_latency = [row["single_judge_latency_s"] for row in rows]
    return {
        "agreement_rule": "all three critics share the same pass/fail verdict",
        "n_agreed": len(agreed),
        "n_escalated": len(escalated),
        "n_cases": len(rows),
        "per_call_tokens_recorded": False,
        "per_call_latency_recorded": False,
        "notes": (
            "The saved run recorded tokens, latency, and LLM calls for the "
            "always-on pipeline (three critics plus the adjudicator) and for "
            "the single judge. It did not record tokens or latency for each "
            "call, so escalate-only token usage and latency cannot be computed "
            "from this run. LLM calls for escalate-only are 3 when critics "
            "agree and 4 when the adjudicator runs, matching the recorded "
            "always-on count of 4 calls per case."
        ),
        "always_on": {
            "tokens_per_case_mean": _mean(arb_tokens),
            "latency_p50_s": _median(arb_latency),
            "latency_p95_s": _p95(arb_latency),
            "llm_calls_per_case_mean": _mean(row["arbitration_calls"] for row in rows),
        },
        "single_judge": {
            "tokens_per_case_mean": _mean(judge_tokens),
            "latency_p50_s": _median(judge_latency),
            "latency_p95_s": _p95(judge_latency),
            "llm_calls_per_case_mean": _mean(row["single_judge_calls"] for row in rows),
        },
        "escalate_only_calls": {
            "llm_calls_total": sum(row["escalate_only_calls"] for row in rows),
            "llm_calls_per_case_mean": _mean(row["escalate_only_calls"] for row in rows),
        },
        "always_on_recorded_cost_when_critics_agree": _subset_cost(agreed),
        "always_on_recorded_cost_when_critics_disagree": _subset_cost(escalated),
        "score_gap_disagreement_cases": sum(
            1 for row in rows if row["score_gap_disagreements"] > 0
        ),
    }


def _fmt_ci(ci):
    return f"({ci[0]:.3f}, {ci[1]:.3f})"


def format_report(result):
    lines = [
        f"Cases: {result['n_cases']}",
        f"Bootstrap: {result['n_boot']} resamples, seed {result['seed']}",
        "",
        "Accuracy and bootstrap 95% CI",
    ]
    for name, row in result["accuracy"].items():
        lines.append(
            f"  {name}: {row['n_correct']}/{row['n']} = {row['accuracy']:.3f}, "
            f"95% CI {_fmt_ci(row['ci95'])}"
        )
    lines += ["", "Paired accuracy differences"]
    for name, row in result["comparisons"].items():
        m = row["mcnemar"]
        lines.append(
            f"  {name}: {row['delta']:+.3f}, 95% CI {_fmt_ci(row['ci95'])}, "
            f"discordant {m['a_right_b_wrong']} vs {m['b_right_a_wrong']}, "
            f"McNemar exact p={m['p_value']:.4f}"
        )

    cal = result["calibration"]
    ece = cal["critic_majority_ece"]
    lines += [
        "",
        "Calibration",
        f"  {cal['notes']['scores']}",
        f"  {cal['notes']['adjudicator_confidence']}",
        f"  {cal['notes']['critics']}",
        f"  {cal['notes']['critic_majority']}",
        f"  critic majority ECE: {ece['ece']:.4f}",
        "  critic majority reliability bins:",
    ]
    for row in ece["bins"]:
        lines.append(
            f"    conf={row['bin']:.4f}: n={row['n']}, acc={row['accuracy']:.3f}, "
            f"mean_conf={row['mean_confidence']:.3f}, gap={row['gap']:.3f}"
        )
    lines.append("  adjudicator confidence reliability:")
    for row in cal["adjudicator_confidence_reliability"]:
        acc = "n/a" if row["accuracy"] is None else f"{row['accuracy']:.3f}"
        lines.append(
            f"    {row['confidence']}: {row['n_correct']}/{row['n']}, accuracy {acc}"
        )
    for model, table in cal["score_reliability"].items():
        lines.append(f"  {model} score reliability:")
        for row in table:
            if row["n"] == 0:
                continue
            lines.append(
                f"    score {row['score']}: n={row['n']}, "
                f"pred_fail={row['predicted_fail']}, label_fail={row['label_fail']}, "
                f"correct={row['n_correct']}/{row['n']}"
            )

    esc = result["escalation"]
    lines += [
        "",
        "Escalate only on disagreement",
        f"  agreement rule: {esc['agreement_rule']}",
        f"  decided by critic agreement: {esc['n_agreed']}/{esc['n_cases']}",
        f"  escalated to the adjudicator: {esc['n_escalated']}/{esc['n_cases']}",
        f"  {esc['notes']}",
        (
            f"  always-on recorded tokens/case mean: "
            f"{esc['always_on']['tokens_per_case_mean']:.0f}, "
            f"latency p50 {esc['always_on']['latency_p50_s']:.2f}s, "
            f"p95 {esc['always_on']['latency_p95_s']:.2f}s, "
            f"calls {esc['always_on']['llm_calls_per_case_mean']:.2f}"
        ),
        (
            f"  single judge recorded tokens/case mean: "
            f"{esc['single_judge']['tokens_per_case_mean']:.0f}, "
            f"latency p50 {esc['single_judge']['latency_p50_s']:.2f}s, "
            f"p95 {esc['single_judge']['latency_p95_s']:.2f}s, "
            f"calls {esc['single_judge']['llm_calls_per_case_mean']:.2f}"
        ),
        (
            f"  escalate-only LLM calls: {esc['escalate_only_calls']['llm_calls_total']} "
            f"total, {esc['escalate_only_calls']['llm_calls_per_case_mean']:.2f} per case"
        ),
        (
            f"  score-gap disagreement cases (delta >= threshold): "
            f"{esc['score_gap_disagreement_cases']}"
        ),
    ]
    for label, key in (
        ("critics agree", "always_on_recorded_cost_when_critics_agree"),
        ("critics disagree", "always_on_recorded_cost_when_critics_disagree"),
    ):
        cost = esc[key]
        lines.append(
            f"  always-on recorded cost when {label}: n={cost['n']}, "
            f"tokens/case mean {cost['tokens_per_case_mean']:.0f}, "
            f"latency p50 {cost['latency_p50_s']:.2f}s, "
            f"p95 {cost['latency_p95_s']:.2f}s, "
            f"calls {cost['llm_calls_per_case_mean']:.2f}"
        )

    lines += ["", "Unanimous audit replay"]
    for replay in result.get("unanimous_audit", []):
        override_ids = replay["unanimous_override_ids"]
        override_text = ", ".join(override_ids) if override_ids else "none"
        audited = ", ".join(replay["audited_ids"]) if replay["audited_ids"] else "none"
        lines += [
            (
                f"  rate {replay['unanimous_audit_rate']:.2f}, seed {replay['audit_seed']}: "
                f"{replay['n_correct']}/{replay['n_cases']} correct, "
                f"audited {replay['n_audited']}/{replay['n_unanimous']} unanimous cases, "
                f"LLM calls {replay['llm_calls_total']} total, "
                f"{replay['llm_calls_per_case']:.2f} per case"
            ),
            f"    audited ids: {audited}",
            (
                f"    unanimous adjudicator disagreements: "
                f"{replay['n_unanimous_overrides']} ({override_text})"
            ),
        ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=DEFAULT_RUN, help="finished benchmark run directory")
    parser.add_argument("--cases", default=CASES_PATH)
    parser.add_argument("--json-out", default=None, help="optional path for the JSON report")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--audit-seed", type=int, default=AUDIT_SEED)
    parser.add_argument(
        "--audit-rates",
        default="0,0.1,0.2",
        help="comma-separated unanimous audit rates to replay, each in [0, 1]",
    )
    args = parser.parse_args()

    audit_rates = tuple(resolve_audit_rate(part.strip()) for part in args.audit_rates.split(",") if part.strip())
    cases = load_cases(args.cases)
    done = load_progress(args.run)
    result = analyze(
        cases,
        done,
        n_boot=args.n_boot,
        seed=args.seed,
        audit_rates=audit_rates,
        audit_seed=args.audit_seed,
    )
    result["run"] = os.path.basename(os.path.abspath(args.run))
    print(format_report(result), end="")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    return result


if __name__ == "__main__":
    main()
