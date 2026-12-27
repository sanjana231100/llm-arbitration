import importlib.util
import math

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "analyze_uncertainty", ROOT / "eval" / "analyze_uncertainty.py"
)
analyze_uncertainty = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyze_uncertainty)

RUN_DIR = ROOT / "eval" / "results" / "arbitration_run_20261205_201816"


def test_bootstrap_accuracy_ci_is_deterministic_and_covers_point_estimate():
    correct = [1, 1, 1, 1, 0, 1, 1, 0, 1, 1]
    first = analyze_uncertainty.bootstrap_accuracy_ci(correct, n_boot=2000, seed=7)
    second = analyze_uncertainty.bootstrap_accuracy_ci(correct, n_boot=2000, seed=7)
    assert first == second
    assert first["n_correct"] == 8
    assert first["accuracy"] == 0.8
    lo, hi = first["ci95"]
    assert 0.0 <= lo <= first["accuracy"] <= hi <= 1.0
    assert lo < hi


def test_bootstrap_accuracy_ci_is_degenerate_when_every_case_is_correct():
    correct = [1] * 12
    result = analyze_uncertainty.bootstrap_accuracy_ci(correct, n_boot=500, seed=7)
    assert result["accuracy"] == 1.0
    assert result["ci95"] == [1.0, 1.0]


def test_paired_bootstrap_diff_ci_is_zero_for_identical_methods():
    correct = [1, 0, 1, 1, 0, 1]
    result = analyze_uncertainty.paired_bootstrap_diff_ci(correct, correct, n_boot=1000, seed=7)
    assert result["delta"] == 0.0
    assert result["ci95"] == [0.0, 0.0]
    assert result["a_right_b_wrong"] == 0
    assert result["b_right_a_wrong"] == 0


def test_paired_bootstrap_diff_ci_detects_one_sided_gain():
    weaker = [1, 1, 0, 0, 1, 0, 1, 0]
    stronger = [1, 1, 1, 0, 1, 1, 1, 0]
    result = analyze_uncertainty.paired_bootstrap_diff_ci(stronger, weaker, n_boot=2000, seed=7)
    assert result["delta"] == 0.25
    assert result["a_right_b_wrong"] == 2
    assert result["b_right_a_wrong"] == 0
    lo, hi = result["ci95"]
    assert lo >= 0.0
    assert hi >= result["delta"]


def test_mcnemar_exact_matches_hand_computed_p_value():
    a = [1, 1, 1, 0, 1]
    b = [1, 0, 0, 1, 1]
    result = analyze_uncertainty.mcnemar_exact(a, b)
    # discordant pairs: a right / b wrong = 2, b right / a wrong = 1
    # two-sided exact p = 2 * (C(3,0) + C(3,1)) / 8 = 1.0
    assert result["a_right_b_wrong"] == 2
    assert result["b_right_a_wrong"] == 1
    assert result["p_value"] == 1.0

    all_one_way_a = [1, 1, 1, 1, 1, 1]
    all_one_way_b = [0, 0, 0, 0, 0, 0]
    one_way = analyze_uncertainty.mcnemar_exact(all_one_way_a, all_one_way_b)
    assert one_way["a_right_b_wrong"] == 6
    assert one_way["b_right_a_wrong"] == 0
    assert math.isclose(one_way["p_value"], 2 * (1 / 64), rel_tol=0, abs_tol=1e-12)


def test_ece_is_zero_when_confidence_matches_accuracy_in_each_bin():
    confidences = [0.2, 0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8, 0.8]
    correct = [0, 0, 0, 0, 1, 1, 1, 1, 1, 0]
    result = analyze_uncertainty.expected_calibration_error(confidences, correct, n_bins=None)
    assert result["ece"] == 0.0
    assert len(result["bins"]) == 2


def test_ece_matches_hand_computed_gap_on_two_bins():
    # bin 0.9: 4 cases, 2 correct, acc=0.5, gap=0.4
    # bin 0.6: 2 cases, 2 correct, acc=1.0, gap=0.4
    # ECE = (4/6)*0.4 + (2/6)*0.4 = 0.4
    confidences = [0.9, 0.9, 0.9, 0.9, 0.6, 0.6]
    correct = [1, 1, 0, 0, 1, 1]
    result = analyze_uncertainty.expected_calibration_error(confidences, correct, n_bins=None)
    assert math.isclose(result["ece"], 0.4, rel_tol=0, abs_tol=1e-12)
    by_bin = {row["bin"]: row for row in result["bins"]}
    assert by_bin[0.9]["accuracy"] == 0.5
    assert by_bin[0.6]["accuracy"] == 1.0


def test_ece_equal_width_bins_put_confidence_one_in_the_last_bin():
    confidences = [0.05, 0.15, 1.0]
    correct = [0, 0, 1]
    result = analyze_uncertainty.expected_calibration_error(confidences, correct, n_bins=10)
    bins = {row["bin"]: row for row in result["bins"]}
    assert 0 in bins and bins[0]["n"] == 1
    assert 1 in bins and bins[1]["n"] == 1
    assert 9 in bins and bins[9]["n"] == 1
    # gaps: |0-0.05| , |0-0.15|, |1-1.0|
    expected = (1 / 3) * 0.05 + (1 / 3) * 0.15 + (1 / 3) * 0.0
    assert math.isclose(result["ece"], expected, rel_tol=0, abs_tol=1e-12)


def test_score_reliability_counts_empty_and_filled_bins():
    scores = [2, 2, 9]
    predicted_fail = [True, True, False]
    labels_fail = [True, False, False]
    rows = analyze_uncertainty.score_reliability(scores, predicted_fail, labels_fail)
    by_score = {row["score"]: row for row in rows}
    assert by_score[2]["n"] == 2
    assert by_score[2]["n_correct"] == 1
    assert by_score[9]["n"] == 1
    assert by_score[9]["accuracy"] == 1.0
    assert by_score[1]["n"] == 0
    assert by_score[1]["accuracy"] is None


def test_saved_50_case_run_matches_published_accuracies_and_runs_cleanly():
    cases = analyze_uncertainty.load_cases()
    done = analyze_uncertainty.load_progress(RUN_DIR)
    result = analyze_uncertainty.analyze(cases, done, n_boot=200, seed=7)

    assert result["n_cases"] == 50
    assert result["accuracy"]["adjudicator"]["n_correct"] == 48
    assert result["accuracy"]["single_judge"]["n_correct"] == 47
    assert result["accuracy"]["critic_majority"]["n_correct"] == 42
    assert result["accuracy"]["adjudicator"]["accuracy"] == 0.96
    assert result["accuracy"]["single_judge"]["accuracy"] == 0.94
    assert result["accuracy"]["critic_majority"]["accuracy"] == 0.84

    vs_judge = result["comparisons"]["adjudicator_minus_single_judge"]
    assert vs_judge["delta"] == 0.96 - 0.94
    assert vs_judge["a_right_b_wrong"] == 1
    assert vs_judge["b_right_a_wrong"] == 0

    vs_majority = result["comparisons"]["adjudicator_minus_critic_majority"]
    assert vs_majority["a_right_b_wrong"] == 6
    assert vs_majority["b_right_a_wrong"] == 0

    assert result["accuracy"]["escalate_only"]["n_correct"] == 48
    assert result["accuracy"]["escalate_only"]["accuracy"] == 0.96
    assert result["escalation"]["n_agreed"] == 38
    assert result["escalation"]["n_escalated"] == 12
    assert result["escalation"]["per_call_tokens_recorded"] is False
    assert result["escalation"]["per_call_latency_recorded"] is False
    assert result["escalation"]["escalate_only_calls"]["llm_calls_total"] == 162
    assert result["escalation"]["always_on"]["llm_calls_per_case_mean"] == 4
    assert result["escalation"]["score_gap_disagreement_cases"] == 18

    cal = result["calibration"]
    assert cal["probability_ece_applicable"]["adjudicator_score"] is False
    assert cal["probability_ece_applicable"]["single_judge_score"] is False
    assert cal["probability_ece_applicable"]["critic_majority_vote_share"] is True
    filled = [row for row in cal["score_reliability"]["adjudicator"] if row["n"]]
    assert sum(row["n"] for row in filled) == 50
    conf_rows = cal["adjudicator_confidence_reliability"]
    assert sum(row["n"] for row in conf_rows) == 50
    majority_ece = cal["critic_majority_ece"]
    assert 0.0 <= majority_ece["ece"] <= 1.0
    vote_bins = {round(row["bin"], 10) for row in majority_ece["bins"]}
    assert vote_bins <= {round(2 / 3, 10), 1.0}
    assert sum(row["n"] for row in majority_ece["bins"]) == 50


def test_analyze_script_cli_runs_on_saved_outputs(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        ["analyze_uncertainty.py", "--run", str(RUN_DIR), "--n-boot", "200"],
    )
    payload = analyze_uncertainty.main()
    captured = capsys.readouterr()
    assert payload["n_cases"] == 50
    assert payload["accuracy"]["adjudicator"]["n_correct"] == 48
    assert "adjudicator: 48/50" in captured.out
    assert "single_judge: 47/50" in captured.out
    assert "critic_majority: 42/50" in captured.out
    assert "critic majority ECE:" in captured.out
    assert "escalate_only: 48/50" in captured.out
    assert "decided by critic agreement: 38/50" in captured.out
    assert "escalated to the adjudicator: 12/50" in captured.out
    assert "did not record tokens or latency for each call" in captured.out
    assert "Unanimous audit replay" in captured.out
    assert "rate 0.00" in captured.out
    assert "rate 0.10" in captured.out
    assert "rate 0.20" in captured.out
    assert "audited 0/38 unanimous cases, LLM calls 162 total, 3.24 per case" in captured.out
    assert "audited 8/38 unanimous cases, LLM calls 170 total, 3.40 per case" in captured.out
    assert "audited 13/38 unanimous cases, LLM calls 175 total, 3.50 per case" in captured.out
    assert "unanimous adjudicator disagreements: 0 (none)" in captured.out


def test_unanimous_audit_replay_at_zero_matches_escalate_only():
    cases = analyze_uncertainty.load_cases()
    done = analyze_uncertainty.load_progress(RUN_DIR)
    rows = analyze_uncertainty.collect_cases(cases, done)
    replay = analyze_uncertainty.replay_unanimous_audit(rows, 0.0, seed=7)
    assert replay["n_unanimous"] == 38
    assert replay["n_disagreement"] == 12
    assert replay["n_audited"] == 0
    assert replay["audited_ids"] == []
    assert replay["n_unanimous_overrides"] == 0
    assert replay["llm_calls_total"] == 162
    assert replay["llm_calls_per_case"] == 162 / 50
    assert replay["n_correct"] == 48


def test_unanimous_audit_replay_at_one_sends_every_unanimous_case():
    cases = analyze_uncertainty.load_cases()
    done = analyze_uncertainty.load_progress(RUN_DIR)
    rows = analyze_uncertainty.collect_cases(cases, done)
    replay = analyze_uncertainty.replay_unanimous_audit(rows, 1.0, seed=7)
    assert replay["n_audited"] == 38
    assert replay["llm_calls_total"] == 200
    assert replay["llm_calls_per_case"] == 4.0
    assert replay["n_unanimous_overrides"] == 0
    assert replay["n_correct"] == 48


def test_unanimous_audit_replay_fractional_rate_is_deterministic():
    cases = analyze_uncertainty.load_cases()
    done = analyze_uncertainty.load_progress(RUN_DIR)
    rows = analyze_uncertainty.collect_cases(cases, done)
    first = analyze_uncertainty.replay_unanimous_audit(rows, 0.1, seed=7)
    second = analyze_uncertainty.replay_unanimous_audit(rows, 0.1, seed=7)
    other = analyze_uncertainty.replay_unanimous_audit(rows, 0.2, seed=7)
    assert first == second
    assert first["n_audited"] == 8
    assert first["audited_ids"] == [
        "clean_04",
        "clean_07",
        "clean_09",
        "clean_11",
        "clean_12",
        "factual_02",
        "logical_07",
        "logical_08",
    ]
    assert first["llm_calls_total"] == 170
    assert first["llm_calls_per_case"] == 170 / 50
    assert first["n_correct"] == 48
    assert other["n_audited"] == 13
    assert other["audited_ids"] == [
        "clean_02",
        "clean_04",
        "clean_07",
        "clean_09",
        "clean_11",
        "clean_12",
        "clean_15",
        "factual_02",
        "factual_06",
        "factual_07",
        "factual_10",
        "logical_07",
        "logical_08",
    ]
    assert other["llm_calls_total"] == 175
    assert other["llm_calls_per_case"] == 175 / 50
    assert other["n_correct"] == 48
    assert first["n_unanimous_overrides"] == 0
    assert other["n_unanimous_overrides"] == 0


@pytest.mark.parametrize("rate", [-0.1, 1.1, float("nan")])
def test_unanimous_audit_replay_rejects_out_of_range_rate(rate):
    with pytest.raises(ValueError, match="unanimous_audit_rate"):
        analyze_uncertainty.replay_unanimous_audit([], rate)
