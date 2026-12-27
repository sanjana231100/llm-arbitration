"""
Benchmark the arbitration system against a single LLM judge on 50 labeled outputs.

Run from the project root:

    python eval/run_benchmark.py              # resumes the latest unfinished run, or starts one
    python eval/run_benchmark.py --fresh      # start a new run
    python eval/run_benchmark.py --limit 5    # quick check on the first 5 cases
    python eval/run_benchmark.py --pace 60    # pause 60s between cases to stay under Groq's per-minute limit
    python eval/run_benchmark.py --adjudication-mode on_disagreement
    python eval/run_benchmark.py --report eval/results/arbitration_run_XXXX

Both systems see the same prompt and output. A case is predicted "fail" when the final
score is below 6, the same pass/fail rule the critics use.

What it measures:
    accuracy, precision, recall, F1 and AUROC against the labels
    Groq tokens and API calls per case, retries included
    false positives on clean outputs, recall per error category
    localization: did a confirmed issue quote the planted flawed span
    adjudicator effect: how often the final verdict differs from the critic majority
    latency per case and Groq tokens per case

The Ollama fallback in arbitration/inference.py is disabled here so every result comes from
the Groq models it claims to. Progress is saved after each system finishes a case; when
Groq's daily limit is hit, rerun the same command later to continue.
"""

import argparse
import glob
import json
import os
import random
import re
import statistics
import sys
import threading
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import instructor
from groq import Groq

from arbitration import adjudicator as adjudicator_module
from arbitration.config import get_settings
from arbitration.critics import completeness, factual, logical
from arbitration.audit import reset_audit_rng, resolve_unanimous_audit_rate
from arbitration.graph import arbitration_graph, resolve_adjudication_mode
from arbitration.inference import CRITIC_MODELS
from arbitration.schemas import CriticReport

CASES_PATH = os.path.join(ROOT, "eval", "benchmark_cases.json")
RESULTS_DIR = os.path.join(ROOT, "eval", "results")
PASS_THRESHOLD = 6
MAX_SHORT_WAIT_S = 90
MODELS = dict(CRITIC_MODELS, single_judge=CRITIC_MODELS["adjudicator"])

SINGLE_JUDGE_PROMPT = """You are an expert evaluator of LLM-generated text. Evaluate the response on three dimensions:

1. Factual accuracy: are the claims, numbers, dates and names correct?
2. Logical consistency: does the reasoning hold, and do conclusions follow from the premises?
3. Completeness: does the response fully answer every part of the question?

Be precise. When you flag an issue, quote the exact text and explain what is wrong with it.
Score the output from 1 to 10 where 10 means fully accurate, logical and complete.
Give a verdict of pass if score >= 6, fail if score < 6."""


class RateLimitHit(Exception):
    pass


_usage_lock = threading.Lock()
_usage = {"prompt": 0, "completion": 0, "calls": 0}


def _reset_usage():
    with _usage_lock:
        _usage.update(prompt=0, completion=0, calls=0)


def _read_usage():
    with _usage_lock:
        return dict(_usage)


def _error_text(e):
    parts, seen = [], set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        parts.append(f"{type(e).__name__}: {e}")
        e = e.__cause__ or e.__context__
    return " | ".join(parts)


def _is_rate_limit(text):
    t = text.lower()
    return "ratelimiterror" in t or "429" in t or "rate_limit" in t or "rate limit" in t


def _retry_after_seconds(text):
    m = re.search(r"try again in\s+((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?|[\d.]+ms)", text)
    if not m:
        return None
    s = m.group(1)
    if s.endswith("ms") and "m" not in s[:-2]:
        return float(s[:-2]) / 1000
    return sum(float(v) * {"h": 3600, "m": 60, "s": 1}[u] for v, u in re.findall(r"([\d.]+)([hms])", s))


def with_rate_limit(fn, *args, **kwargs):
    for attempt in range(6):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            text = _error_text(e)
            if not _is_rate_limit(text):
                raise
            wait = _retry_after_seconds(text)
            if wait is not None and wait <= MAX_SHORT_WAIT_S and attempt < 5:
                print(f"    rate limited, waiting {wait:.0f}s")
                time.sleep(wait + 1)
                continue
            raise RateLimitHit(text) from e


def _counting_groq():
    raw = Groq(api_key=get_settings().groq_api_key)
    original = raw.chat.completions.create

    def counted(*args, **kwargs):
        response = original(*args, **kwargs)
        usage = getattr(response, "usage", None)
        with _usage_lock:
            _usage["calls"] += 1
            if usage is not None:
                _usage["prompt"] += getattr(usage, "prompt_tokens", 0) or 0
                _usage["completion"] += getattr(usage, "completion_tokens", 0) or 0
        return response

    raw.chat.completions.create = counted
    return raw


def groq_only_call_model(critic, system_prompt, user_message, response_model):
    client = instructor.from_groq(_counting_groq(), mode=instructor.Mode.JSON)
    return client.chat.completions.create(
        model=MODELS[critic],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        response_model=response_model,
        max_retries=3,
    )


for module in (factual, logical, completeness, adjudicator_module):
    module.call_model = groq_only_call_model


def preflight():
    client = Groq(api_key=get_settings().groq_api_key)
    for model in sorted(set(MODELS.values())):
        try:
            with_rate_limit(
                client.chat.completions.create,
                model=model,
                messages=[{"role": "user", "content": "Reply with OK."}],
                max_tokens=5,
            )
            print(f"  ok   {model}")
        except RateLimitHit:
            print(f"  rate limited: {model}. Try again after the limit resets.")
            return False
        except Exception as e:
            print(f"  FAIL {model}: {_error_text(e)[:300]}")
            print("  If the model was decommissioned, update CRITIC_MODELS in arbitration/inference.py.")
            return False
    return True


def run_system(case, adjudication_mode="always", unanimous_audit_rate=0.0):
    def attempt():
        _reset_usage()
        start = time.perf_counter()
        out = arbitration_graph.invoke({
            "llm_output": case["output"],
            "original_prompt": case["prompt"],
            "adjudication_mode": adjudication_mode,
            "unanimous_audit_rate": unanimous_audit_rate,
        })
        return out, time.perf_counter() - start

    state, latency = with_rate_limit(attempt)
    verdict = state["verdict"]
    critics = [state["factual_report"], state["logical_report"], state["completeness_report"]]
    return {
        "score": verdict.overall_score,
        "confidence": verdict.confidence.value,
        "issues": [
            {"quote": i.quote, "issue": i.issue, "severity": i.severity.value, "flagged_by": i.flagged_by}
            for i in verdict.confirmed_issues
        ],
        "dismissed": len(verdict.dismissed_flags),
        "critics": [
            {"name": c.critic_name, "score": c.score, "verdict": c.verdict.value, "flags": len(c.flags)}
            for c in critics
        ],
        "disagreements": len(state["disagreements"] or []),
        "escalated": bool(state.get("escalated", True)),
        "escalation_reason": state.get("escalation_reason"),
        "unanimous_override": bool(state.get("unanimous_override", False)),
        "adjudication_mode": adjudication_mode,
        "unanimous_audit_rate": unanimous_audit_rate,
        "latency_s": round(latency, 2),
        "usage": _read_usage(),
    }


def run_baseline(case):
    def attempt():
        _reset_usage()
        start = time.perf_counter()
        out = groq_only_call_model(
            "single_judge",
            SINGLE_JUDGE_PROMPT,
            f"Original question: {case['prompt']}\n\nEvaluate this response:\n\n{case['output']}",
            CriticReport,
        )
        return out, time.perf_counter() - start

    report, latency = with_rate_limit(attempt)
    return {
        "score": report.score,
        "issues": [{"quote": f.quote, "issue": f.issue, "severity": f.severity.value} for f in report.flags],
        "latency_s": round(latency, 2),
        "usage": _read_usage(),
    }


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def localized(planted, issues):
    if not planted:
        return None
    p = _tokens(planted)
    for issue in issues:
        q = _tokens(issue["quote"])
        if not q:
            continue
        overlap = len(set(p) & set(q)) / len(set(p))
        if overlap >= 0.6 or " ".join(q) in " ".join(p):
            return True
    return False


def auroc(scores_fail, labels_fail):
    pos = [s for s, y in zip(scores_fail, labels_fail) if y]
    neg = [s for s, y in zip(scores_fail, labels_fail) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def classification(preds, labels):
    tp = sum(p and y for p, y in zip(preds, labels))
    fp = sum(p and not y for p, y in zip(preds, labels))
    fn = sum((not p) and y for p, y in zip(preds, labels))
    tn = sum((not p) and (not y) for p, y in zip(preds, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": round((tp + tn) / len(labels), 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "false_positives_on_clean": fp,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def bootstrap_diff(a, b, iters=2000, seed=7):
    rng = random.Random(seed)
    n = len(a)
    diffs = sorted(sum(b[i] - a[i] for i in [rng.randrange(n) for _ in range(n)]) / n for _ in range(iters))
    return round(diffs[int(0.025 * iters)], 3), round(diffs[int(0.975 * iters)], 3)


def load_progress(run_dir):
    path = os.path.join(run_dir, "progress.jsonl")
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done[(row["id"], row["system"])] = row["result"]
    return done


def build_report(run_dir, cases):
    done = load_progress(run_dir)
    complete = [c for c in cases if (c["id"], "arbitration") in done and (c["id"], "single_judge") in done]
    if not complete:
        print("No cases finished by both systems yet.")
        return None

    labels = [c["label"] == "fail" for c in complete]
    report = {"run": os.path.basename(run_dir), "cases_complete": len(complete), "cases_total": len(cases)}

    correct = {}
    for system in ("arbitration", "single_judge"):
        res = [done[(c["id"], system)] for c in complete]
        preds = [r["score"] < PASS_THRESHOLD for r in res]
        correct[system] = [int(p == y) for p, y in zip(preds, labels)]
        by_cat = {}
        for c, p in zip(complete, preds):
            by_cat.setdefault(c["category"], []).append(p == (c["label"] == "fail"))
        loc = [localized(c["planted_quote"], r["issues"]) for c, r in zip(complete, res)]
        loc = [x for x in loc if x is not None]
        lat = [r["latency_s"] for r in res]
        tok = [r["usage"]["prompt"] + r["usage"]["completion"] for r in res]
        auc = auroc([10 - r["score"] for r in res], labels)
        report[system] = {
            **classification(preds, labels),
            "auroc": round(auc, 3) if auc is not None else None,
            "accuracy_by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
            "localized_planted_span": f"{sum(loc)}/{len(loc)}" if loc else None,
            "latency_p50_s": round(statistics.median(lat), 2),
            "latency_p95_s": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2),
            "tokens_per_case_mean": round(statistics.mean(tok)),
            "llm_calls_per_case_mean": round(statistics.mean(r["usage"]["calls"] for r in res), 2),
        }

    arb = [done[(c["id"], "arbitration")] for c in complete]
    majority = [sum(cr["verdict"] == "fail" for cr in r["critics"]) >= 2 for r in arb]
    any_fail = [any(cr["verdict"] == "fail" for cr in r["critics"]) for r in arb]
    final = [r["score"] < PASS_THRESHOLD for r in arb]
    flips = [(m, f, y) for m, f, y in zip(majority, final, labels) if m != f]
    report["arbitration_internals"] = {
        "critic_majority_rule": classification(majority, labels),
        "any_critic_fails_rule": classification(any_fail, labels),
        "adjudicator_overrode_majority": len(flips),
        "overrides_that_fixed_majority": sum(1 for m, f, y in flips if f == y),
        "overrides_that_broke_majority": sum(1 for m, f, y in flips if m == y),
        "cases_with_disagreement": sum(1 for r in arb if r["disagreements"] > 0),
        "dismissed_flags_total": sum(r["dismissed"] for r in arb),
    }

    a, s = report["arbitration"], report["single_judge"]
    report["comparison"] = {
        "accuracy_delta": round(a["accuracy"] - s["accuracy"], 3),
        "accuracy_delta_ci95": bootstrap_diff(correct["single_judge"], correct["arbitration"]),
        "arbitration_right_judge_wrong": sum(1 for x, y in zip(correct["arbitration"], correct["single_judge"]) if x and not y),
        "judge_right_arbitration_wrong": sum(1 for x, y in zip(correct["arbitration"], correct["single_judge"]) if y and not x),
        "token_ratio": round(a["tokens_per_case_mean"] / s["tokens_per_case_mean"], 2) if s["tokens_per_case_mean"] else None,
        "latency_ratio_p50": round(a["latency_p50_s"] / s["latency_p50_s"], 2) if s["latency_p50_s"] else None,
    }

    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    ai, cmp_ = report["arbitration_internals"], report["comparison"]
    rows = [
        ("Accuracy", "accuracy"), ("Precision (fail)", "precision"), ("Recall (fail)", "recall"),
        ("F1 (fail)", "f1"), ("AUROC", "auroc"), ("False positives on clean", "false_positives_on_clean"),
        ("Planted span localized", "localized_planted_span"), ("Latency p50 (s)", "latency_p50_s"),
        ("Latency p95 (s)", "latency_p95_s"), ("Tokens per case", "tokens_per_case_mean"),
        ("LLM calls per case", "llm_calls_per_case_mean"),
    ]
    lines = [
        f"# Arbitration benchmark: {report['run']}",
        "",
        f"Cases complete: {len(complete)}/{len(cases)} | fail = score < {PASS_THRESHOLD}",
        "",
        "| Metric | Arbitration | Single judge |",
        "|---|---|---|",
    ]
    lines += [f"| {label} | {a[key]} | {s[key]} |" for label, key in rows]
    lines += ["", "| Category | Arbitration | Single judge |", "|---|---|---|"]
    for cat in a["accuracy_by_category"]:
        lines.append(f"| {cat} | {a['accuracy_by_category'][cat]} | {s['accuracy_by_category'].get(cat)} |")
    lines += [
        "",
        f"Accuracy difference (arbitration - judge): {cmp_['accuracy_delta']:+.3f}, 95% CI {cmp_['accuracy_delta_ci95']}",
        f"Arbitration right, judge wrong: {cmp_['arbitration_right_judge_wrong']} | "
        f"judge right, arbitration wrong: {cmp_['judge_right_arbitration_wrong']}",
        f"Cost: {cmp_['token_ratio']}x tokens, {cmp_['latency_ratio_p50']}x p50 latency",
        "",
        "Inside the arbitration system:",
        f"- Critic majority rule accuracy: {ai['critic_majority_rule']['accuracy']} | "
        f"any-critic-fails rule accuracy: {ai['any_critic_fails_rule']['accuracy']}",
        f"- Adjudicator overrode the critic majority {ai['adjudicator_overrode_majority']} times "
        f"({ai['overrides_that_fixed_majority']} fixed it, {ai['overrides_that_broke_majority']} broke it)",
        f"- Cases with critic disagreement: {ai['cases_with_disagreement']} | dismissed flags: {ai['dismissed_flags_total']}",
    ]
    with open(os.path.join(run_dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nReport: {os.path.join(run_dir, 'report.md')}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--report", metavar="RUN_DIR")
    parser.add_argument("--pace", type=float, default=0, help="seconds to pause between cases, outside the timer")
    parser.add_argument(
        "--adjudication-mode",
        default="always",
        choices=("always", "on_disagreement"),
        help="always runs the adjudicator on every case; on_disagreement skips it when critics agree",
    )
    parser.add_argument(
        "--unanimous-audit-rate",
        type=float,
        default=None,
        help="in on_disagreement mode, fraction of unanimous verdicts that still go to the adjudicator",
    )
    parser.add_argument(
        "--audit-seed",
        type=int,
        default=None,
        help="optional RNG seed for unanimous audit sampling",
    )
    args = parser.parse_args()
    adjudication_mode = resolve_adjudication_mode(args.adjudication_mode)
    unanimous_audit_rate = resolve_unanimous_audit_rate(args.unanimous_audit_rate)
    if args.audit_seed is not None:
        os.environ["AUDIT_SEED"] = str(args.audit_seed)
        get_settings.cache_clear()
        reset_audit_rng()

    with open(CASES_PATH) as f:
        cases = json.load(f)["cases"]
    if args.limit:
        cases = cases[: args.limit]

    if args.report:
        build_report(args.report, cases)
        return

    if not get_settings().groq_api_key:
        print("GROQ_API_KEY is not set in .env")
        return

    runs = [] if args.fresh else sorted(glob.glob(os.path.join(RESULTS_DIR, "arbitration_run_*")))
    run_dir = None
    for candidate in reversed(runs):
        done = load_progress(candidate)
        if any((c["id"], s) not in done for c in cases for s in ("arbitration", "single_judge")):
            run_dir = candidate
            break
    if run_dir:
        print(f"Resuming {run_dir}")
    else:
        run_dir = os.path.join(RESULTS_DIR, f"arbitration_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "meta.json"), "w") as f:
            json.dump({
                "started": datetime.now().isoformat(),
                "models": MODELS,
                "pass_threshold": PASS_THRESHOLD,
                "adjudication_mode": adjudication_mode,
                "unanimous_audit_rate": unanimous_audit_rate,
                "audit_seed": args.audit_seed,
            }, f, indent=2)
        print(f"Starting {run_dir}")

    print("Checking Groq models...")
    if not preflight():
        return

    done = load_progress(run_dir)
    progress_path = os.path.join(run_dir, "progress.jsonl")
    first = True
    runners = (
        ("arbitration", lambda case: run_system(case, adjudication_mode, unanimous_audit_rate)),
        ("single_judge", run_baseline),
    )
    for case in cases:
        if args.pace and not first and any((case["id"], s) not in done for s in ("arbitration", "single_judge")):
            time.sleep(args.pace)
        first = False
        for system, runner in runners:
            if (case["id"], system) in done:
                continue
            print(f"[{case['id']}] {system}")
            try:
                result = runner(case)
            except RateLimitHit as e:
                finished = len({k[0] for k in load_progress(run_dir)})
                print(f"\nGroq rate limit reached: {e.args[0][:200]}")
                print(f"Progress saved ({finished}/{len(cases)} cases started). "
                      "Rerun `python eval/run_benchmark.py` after the limit resets to continue.")
                sys.exit(2)
            with open(progress_path, "a") as f:
                f.write(json.dumps({"id": case["id"], "system": system, "result": result}) + "\n")
            print(f"    score={result['score']} latency={result['latency_s']}s "
                  f"tokens={result['usage']['prompt'] + result['usage']['completion']}")

    build_report(run_dir, cases)


if __name__ == "__main__":
    main()
