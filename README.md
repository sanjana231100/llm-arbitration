---
title: LLM Arbitration System
emoji: ⚖
colorFrom: purple
colorTo: blue
sdk: docker
pinned: false
app_port: 7860
---

# LLM Arbitration System

[![CI](https://github.com/sanjana231100/llm-arbitration/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjana231100/llm-arbitration/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Three critics score an LLM answer in parallel. A disagreement check compares those scores, and an adjudicator writes one verdict: a 1-10 score, confirmed issues, and flags it dismisses.

On the 50-case run [`arbitration_run_20261205_201816`](eval/results/arbitration_run_20261205_201816/report.md), the adjudicator was right on 48 cases (accuracy 0.96, bootstrap 95% CI 0.900 to 1.000), a single judge on the same model was right on 47 (0.94, CI 0.860 to 1.000), and a critic-majority baseline was right on 42 (0.84, CI 0.740 to 0.940). The adjudicator overrode that majority 6 times. All 6 fixes matched the label, and none of the overrides broke a majority that was already right.

## Results

50/50 cases finished. A case counts as a fail when the score is below 6. The accuracies 0.96, 0.94, and 0.84 are 48/50, 47/50, and 42/50. Those sums are true positives plus true negatives in [`report.json`](eval/results/arbitration_run_20261205_201816/report.json): 28+20, 27+20, and 22+20.

| Metric | Arbitration | Single judge |
|---|---|---|
| Accuracy | 0.96 | 0.94 |
| Precision (fail) | 1.0 | 1.0 |
| Recall (fail) | 0.933 | 0.9 |
| F1 (fail) | 0.966 | 0.947 |
| AUROC | 1.0 | 1.0 |
| False positives on clean | 0 | 0 |
| Planted span localized | 20/20 | 20/20 |
| Latency p50 (s) | 2.97 | 1.33 |
| Latency p95 (s) | 3.95 | 1.84 |
| Tokens per case | 5978 | 1323 |
| LLM calls per case | 4 | 1 |

| Category | Arbitration | Single judge |
|---|---|---|
| clean | 20/20 | 20/20 |
| factual | 10/10 | 10/10 |
| logical | 10/10 | 10/10 |
| incomplete | 8/10 | 7/10 |

Accuracy difference (arbitration - judge): +0.020, paired bootstrap 95% CI (0.000, 0.060). Arbitration right and judge wrong: 1. Judge right and arbitration wrong: 0. Exact McNemar p = 1.0. That interval includes 0, so the one-case gap is not significant on N=50. The two accuracy intervals also overlap.

Inside the arbitration run: critic majority accuracy 0.84, any-critic-fails accuracy 1.0. The adjudicator overrode the critic majority 6 times (6 fixed it, 0 broke it). Cases with a critic disagreement: 18. Dismissed flags: 5.

### Bootstrap intervals and paired tests

`eval/analyze_uncertainty.py` recomputes these numbers from the saved labels and `progress.jsonl`. It uses 10,000 bootstrap resamples of the 50 cases, seed 7, and the percentile interval at indices `int(0.025 * 10000)` and `int(0.975 * 10000)`. Paired differences reuse the same resampled cases. McNemar p-values are the two-sided exact binomial test on the discordant pairs. Critics are scored from the recorded pass/fail verdict.

| Method | Correct | Accuracy | Bootstrap 95% CI |
|---|---|---|---|
| Adjudicator | 48/50 | 0.960 | (0.900, 1.000) |
| Single judge | 47/50 | 0.940 | (0.860, 1.000) |
| Critic majority | 42/50 | 0.840 | (0.740, 0.940) |
| Factual critic | 41/50 | 0.820 | (0.700, 0.920) |
| Logical critic | 40/50 | 0.800 | (0.680, 0.900) |
| Completeness critic | 49/50 | 0.980 | (0.940, 1.000) |

| Comparison | Difference | Paired 95% CI | Discordant pairs | McNemar exact p |
|---|---|---|---|---|
| Adjudicator - majority | +0.120 | (0.040, 0.220) | 6 vs 0 | 0.03125 |
| Adjudicator - single judge | +0.020 | (0.000, 0.060) | 1 vs 0 | 1.0 |
| Adjudicator - factual critic | +0.140 | (0.060, 0.240) | 7 vs 0 | 0.015625 |
| Adjudicator - logical critic | +0.160 | (0.060, 0.260) | 8 vs 0 | 0.0078125 |
| Adjudicator - completeness critic | -0.020 | (-0.100, 0.040) | 1 vs 2 | 1.0 |
| Single judge - majority | +0.100 | (0.020, 0.200) | 5 vs 0 | 0.0625 |

On N=50, the adjudicator is ahead of critic majority, the factual critic, and the logical critic: each paired interval excludes 0 and each McNemar p-value is below 0.05. The adjudicator versus single judge interval includes 0, and those two accuracy intervals overlap. The adjudicator versus completeness critic interval includes 0, McNemar p = 1.0, and the accuracy intervals overlap. Single judge versus majority has a paired interval that excludes 0, but McNemar p = 0.0625, so that gap is not treated as significant here. Marginal accuracy intervals for majority and the adjudicator also overlap, even though the paired interval for that difference does not.

### Calibration

Saved outputs do not include a probability that the pass/fail decision is correct. Scores are integers from 1 to 10 for answer quality. Adjudicator confidence is categorical (`low`, `medium`, `high`). Critics record a score and a verdict. Probability ECE is therefore not computed from those fields.

Critic majority does have a recorded vote share. Fail-vote share `k/3` is treated as P(fail). The predicted class is fail when at least two critics say fail. Confidence in that class is 2/3 on a 2-1 vote and 1 on a 3-0 vote. ECE uses one bin per distinct confidence:

`ECE = sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)|`

| Bin | n | Accuracy | Mean confidence | Gap |
|---|---|---|---|---|
| confidence 2/3 | 12 | 0.333 | 0.667 | 0.333 |
| confidence 1 | 38 | 1.000 | 1.000 | 0.000 |

Majority ECE on these 50 cases is 0.080. The 2-1 votes were right on 4 of 12 cases.

Adjudicator confidence reliability, using the recorded categorical field:

| Confidence | Correct | Accuracy |
|---|---|---|
| low | 0/0 | n/a |
| medium | 4/4 | 1.000 |
| high | 44/46 | 0.957 |

Both adjudicator misses were labeled `high`. Score-bin reliability tables for the adjudicator, the single judge, and each critic are printed by the analysis script. Those tables group cases by the integer score and report how often the pass/fail rule matched the label.

Reproduce both analyses offline, with no API calls:

```bash
python eval/analyze_uncertainty.py
```

Cost against the single judge: 4.52x tokens, 2.23x p50 latency.

### Escalate only on disagreement

The default pipeline still runs the adjudicator on every case. `adjudication_mode=on_disagreement` runs the adjudicator only when the three critic pass/fail verdicts are not unanimous. When they agree, the verdict uses that shared pass/fail and the median critic score, and the adjudicator call is skipped.

The comparison below is an offline replay of the same saved 50-case run `arbitration_run_20261205_201816`. Critic reports and adjudicator scores are the ones already recorded in `progress.jsonl`. No new cases and no new model calls.

| Method | Correct | Accuracy | Bootstrap 95% CI |
|---|---|---|---|
| Escalate only on disagreement | 48/50 | 0.960 | (0.900, 1.000) |
| Always-on adjudicator | 48/50 | 0.960 | (0.900, 1.000) |
| Single judge | 47/50 | 0.940 | (0.860, 1.000) |
| Critic majority | 42/50 | 0.840 | (0.740, 0.940) |

Escalate-only and the always-on adjudicator made the same pass/fail decision on all 50 cases. Both missed `incomplete_02` and `incomplete_03`. Escalate-only minus always-on: +0.000, paired 95% CI (0.000, 0.000), McNemar p = 1.0. Escalate-only minus single judge: +0.020, CI (0.000, 0.060), 1 vs 0, McNemar p = 1.0. Escalate-only minus critic majority: +0.120, CI (0.040, 0.220), 6 vs 0, McNemar p = 0.03125.

Critics agreed on 38 cases and disagreed on 12, so the adjudicator would run on 12/50 cases. LLM calls on the saved always-on run were 4 per case. Skipping the adjudicator on the 38 agreement cases gives 162 calls, 3.24 per case.

The saved run recorded tokens and latency for the full always-on pipeline and for the single judge. It did not record tokens or latency for each call, so escalate-only token usage and latency cannot be computed from this run. Later live runs log tokens and latency for each critic and adjudicator call, so a new run can compare `always` with `on_disagreement`.

| Recorded cost | Always-on adjudicator | Single judge |
|---|---|---|
| Tokens per case | 5978 | 1323 |
| Latency p50 (s) | 2.97 | 1.33 |
| Latency p95 (s) | 3.95 | 1.84 |
| LLM calls per case | 4 | 1 |

Always-on recorded cost split by the escalate-only agreement rule, still including the adjudicator call on every case:

| Critics | n | Tokens per case | Latency p50 (s) | Latency p95 (s) | LLM calls per case |
|---|---|---|---|---|---|
| Agree | 38 | 5955 | 2.87 | 3.95 | 4 |
| Disagree | 12 | 6050 | 3.11 | 3.92 | 4 |

Request the mode with `ADJUDICATION_MODE=on_disagreement`, or with `"adjudication_mode": "on_disagreement"` on `POST /v1/arbitrate`.

### Unanimous audit slice

`unanimous_audit_rate` (default `0.0`, range `[0.0, 1.0]`) applies in `on_disagreement` mode. After the critics agree, that fraction of cases still goes to the adjudicator. `audit_seed` makes the draws repeatable. The response records `escalation_reason` as `disagreement` or `unanimous_audit`, and `unanimous_override` when an audited adjudicator pass/fail differs from the unanimous critic verdict.

The table below is an offline replay of `arbitration_run_20261205_201816` with `python eval/analyze_uncertainty.py`. Replay walks the 50 cases in dataset order and draws from `random.Random(7)` on unanimous cases when the rate is between 0 and 1. On this saved run the adjudicator matched the unanimous critic verdict on all 38 agreement cases, so every audited case kept the same pass/fail decision.

| `unanimous_audit_rate` | Unanimous cases audited | LLM calls | Calls per case | Unanimous adjudicator disagreements | Correct |
|---|---|---|---|---|---|
| 0.00 | 0/38 | 162 | 3.24 | 0 | 48/50 |
| 0.10 | 8/38 | 170 | 3.40 | 0 | 48/50 |
| 0.20 | 13/38 | 175 | 3.50 | 0 | 48/50 |

Set the rate with `UNANIMOUS_AUDIT_RATE`, with `"unanimous_audit_rate"` on `POST /v1/arbitrate`, or with `python eval/run_benchmark.py --adjudication-mode on_disagreement --unanimous-audit-rate 0.1 --audit-seed 7`.

## Live demo

[huggingface.co/spaces/sanjana231100/llm-arbitration](https://huggingface.co/spaces/sanjana231100/llm-arbitration)

The Space publishes port 7860, which is the Streamlit UI. `start.sh` also runs the API on port 8000 inside the container, and the UI calls that API at `http://localhost:8000`.

## Quickstart

```bash
git clone https://github.com/sanjana231100/llm-arbitration
cd llm-arbitration
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put `GROQ_API_KEY` in `.env`. Then, in two terminals:

```bash
uvicorn api.main:app --reload --port 8000
streamlit run ui/app.py
```

| Method | Path | What it does |
|---|---|---|
| POST | `/v1/arbitrate` | Score one output. Optional `adjudication_mode` is `always` (default) or `on_disagreement`. Optional `unanimous_audit_rate` is a float in `[0.0, 1.0]` |
| POST | `/v1/arbitrate/batch` | Score up to 20 outputs |
| GET | `/v1/arbitrations/{id}` | Fetch a stored verdict |
| GET | `/v1/analytics` | Critic scores and disagreement counts |
| GET | `/health` | Liveness check. Returns `{"status": "ok"}` |
| GET | `/metrics` | Prometheus metrics for request latency, tokens, and errors |
| GET | `/docs` | OpenAPI docs |

## Observability and load test

Each critic and adjudicator call logs latency and token counts when the backend reports usage. If a backend omits usage, the log records the tokens as missing rather than filling in a guess. `GET /metrics` exposes Prometheus counters and histograms for request latency, request errors, call latency, tokens, and call errors. Labels include `adjudication_mode`, so `always` and `on_disagreement` can be compared. The default pipeline is unchanged: `ADJUDICATION_MODE` still defaults to `always`, and `UNANIMOUS_AUDIT_RATE` still defaults to `0.0`.

`python eval/load_test.py` starts a local API with `CRITIC_BACKEND=mock`. That backend returns fixed critic reports, sleeps `MOCK_CALL_LATENCY_MS` (default 15), and reports token counts derived from the prompt text. It makes no Groq or Ollama calls and needs no API keys. Concurrency must be between 10 and 50. The script reports requests per second, p50/p95/p99 latency, timeout rate, error rate, and token cost when the mock usage is present.

The numbers below were measured in this environment with that mocked backend. Half of the payloads make the mock critics agree, and half make them disagree, so `on_disagreement` skips the adjudicator on the agreement half. Token counts are mock tokens from that backend, not live Groq usage.

```bash
python eval/load_test.py --concurrency 20 --requests 40 --compare-modes
python eval/load_test.py --concurrency 50 --requests 50 --compare-modes
```

| Mode | Concurrency | Requests | RPS | p50 (s) | p95 (s) | p99 (s) | Timeout rate | Error rate | Tokens | LLM calls |
|---|---|---|---|---|---|---|---|---|---|---|
| always | 20 | 40 | 35.87 | 0.3651 | 0.9076 | 0.9987 | 0.000 | 0.000 | 32460 mock tokens | 160 |
| on_disagreement | 20 | 40 | 37.47 | 0.2635 | 0.7730 | 0.9871 | 0.000 | 0.000 | 26340 mock tokens | 140 |
| always | 50 | 50 | 29.89 | 1.1518 | 1.4934 | 1.5639 | 0.000 | 0.000 | 40575 mock tokens | 200 |
| on_disagreement | 50 | 50 | 28.34 | 1.2099 | 1.6475 | 1.7416 | 0.000 | 0.000 | 32925 mock tokens | 175 |

On the 40-request run, `always` made 160 mocked calls and `on_disagreement` made 140. On the 50-request run the counts were 200 and 175. CI runs `python eval/load_test.py --smoke`, which hits `/health` and `/metrics` and then sends 10 concurrent mocked requests in both modes.

The MCP server calls the API on port 8000, so start the API first:

```bash
python mcp_server/server.py
```

```json
{
  "mcpServers": {
    "llm-arbitration": {
      "command": "/path/to/.venv/bin/python",
      "args": ["/path/to/mcp_server/server.py"]
    }
  }
}
```

Docker Compose bind-mounts `arbitration_audit.db`. On a fresh clone, create the file first so Docker mounts a file rather than a new directory. The API creates the schema on startup.

```bash
touch arbitration_audit.db
docker compose up
```

## Architecture

```mermaid
flowchart TD
  in[Prompt and LLM output] --> factual["Factual critic<br/>openai/gpt-oss-120b"]
  in --> logical["Logical critic<br/>qwen/qwen3.8-27b"]
  in --> complete["Completeness critic<br/>openai/gpt-oss-20b"]
  factual --> gap[Disagreement check]
  logical --> gap
  complete --> gap
  gap --> adj["Adjudicator<br/>openai/gpt-oss-120b"]
  adj --> out[Verdict]
```

LangGraph starts the three critics from the same input. Each returns a score from 1 to 10, a pass or fail (fail when the score is below 6), and flags. A flag has the quote, what is wrong, a severity, and the evidence. A disagreement is a pair of critic scores whose absolute gap is at least `DISAGREEMENT_THRESHOLD` (default 3).

The adjudicator reads the original prompt, the output, all three reports, and the disagreements. The verdict has:

- an overall score from 1 to 10
- confidence: low, medium, or high
- confirmed issues, with the quote, severity, evidence, and which critics flagged them
- dismissed flags, each with a reason
- a one-paragraph summary

Calls go to Groq through instructor in JSON mode. If Groq errors, `arbitration/inference.py` falls back to a local Ollama model (`llama3.2` unless `OLLAMA_FALLBACK_MODEL` is set). The benchmark turns that fallback off. Each verdict is stored in SQLite. If `WANDB_API_KEY` is set, the API also logs scores, flag counts, and disagreement counts to Weights & Biases.

| Piece | Role |
|---|---|
| LangGraph | Fan-out to the three critics, then the adjudicator |
| Groq | Hosts the four model calls |
| Pydantic + instructor | Structured reports and verdicts |
| FastAPI | HTTP API |
| Streamlit | UI |
| mcp | Tool server in front of the API |
| SQLite | Stored verdicts |
| Docker | Image the Hugging Face Space runs |

## How evaluation works

`eval/benchmark_cases.json` has 50 labeled outputs: 20 clean, and 10 each with one planted factual error, one planted logical error, or a missing part of the answer. Labels are by construction. Factual and logical cases store the flawed span in `planted_quote`.

`eval/run_benchmark.py` sends the same prompt and output through the full graph and through a single judge. The single judge is one prompt covering factual accuracy, logical consistency, and completeness, on `openai/gpt-oss-120b`, the same model as the adjudicator. Both sides fail a case when the score is below 6.

A planted span counts as localized when some confirmed-issue quote shares at least 0.6 of the planted span's distinct tokens, or the quote's tokens occur in order inside that span. Incomplete cases have no planted quote, so the 20/20 localization figure is the 10 factual cases plus the 10 logical cases.

The critic-majority baseline fails a case when at least two critics say fail. Any-critic-fails fails a case when any critic says fail. An override is a case where the majority pass/fail differs from the adjudicator score being below 6. "Fixed" means the adjudicator matched the label and the majority did not.

The script disables the Ollama fallback, so the published scores are from the Groq models above. It counts Groq tokens and calls, retries included. `--pace 60` sleeps 60 seconds between cases. Progress is written after each side finishes a case, and a later run of the same command continues where it stopped.

```bash
python eval/run_benchmark.py --fresh --pace 60
```

The tables above are from run `arbitration_run_20261205_201816` (started 2026-12-05). Bootstrap intervals, calibration, the escalate-only comparison, and the unanimous audit replay for that same saved run are reproduced with `python eval/analyze_uncertainty.py`. A live benchmark defaults to always-on adjudication. `--adjudication-mode on_disagreement` runs the skip path. `--unanimous-audit-rate` sends a fraction of unanimous cases to the adjudicator.

## Limitations and next steps

The gain over the single judge is one case: 48/50 versus 47/50, difference +0.020, paired bootstrap 95% CI (0.000, 0.060), McNemar p = 1.0. That interval includes 0.0. Both sides scored 20/20 on clean outputs (0 false positives), 10/10 on factual errors, and 10/10 on logical errors. The only category split is incomplete answers, 8/10 versus 7/10.

On this set, any-critic-fails scored 1.0, which is higher than the adjudicator. The completeness critic scored 49/50. The majority baseline scored 0.84. The 6 overrides all moved a wrong majority onto the label. The paired interval for adjudicator minus majority excludes 0, and McNemar p = 0.03125. Scores and the adjudicator confidence label are not probabilities, so the only ECE reported here is the majority vote-share ECE of 0.080.

These are 50 constructed items, not a public benchmark set. The single judge uses the adjudicator's model, so the comparison is the pipeline against one combined prompt. Live API calls can still fall back to Ollama. This run disabled that fallback, so the numbers above are Groq only.

The pipeline used 5978 tokens per case against 1323 for the single judge (4.52x), and p50 latency was 2.97 s against 1.33 s (2.23x). p95 was 3.95 s against 1.84 s. Mean LLM calls were 4 against 1.

Next, add more labeled cases, particularly incomplete answers, before treating +0.020 as a stable gap. Repeat the any-critic-fails comparison on that larger set, because that rule won on these 50. A new live run can use the per-call token and latency logs to split cost for the 18 disagreement cases versus the other 32.
