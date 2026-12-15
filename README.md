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

On the 50-case run [`arbitration_run_20261205_201816`](eval/results/arbitration_run_20261205_201816/report.md), the adjudicator was right on 48 cases (accuracy 0.96), a single judge on the same model was right on 47 (0.94), and a critic-majority baseline was right on 42 (0.84). The adjudicator overrode that majority 6 times. All 6 fixes matched the label, and none of the overrides broke a majority that was already right.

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

Accuracy difference (arbitration - judge): +0.020, 95% CI (0.0, 0.06). Arbitration right and judge wrong: 1. Judge right and arbitration wrong: 0.

Inside the arbitration run: critic majority accuracy 0.84, any-critic-fails accuracy 1.0. The adjudicator overrode the critic majority 6 times (6 fixed it, 0 broke it). Cases with a critic disagreement: 18. Dismissed flags: 5.

Cost against the single judge: 4.52x tokens, 2.23x p50 latency.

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
| POST | `/v1/arbitrate` | Score one output |
| POST | `/v1/arbitrate/batch` | Score up to 20 outputs |
| GET | `/v1/arbitrations/{id}` | Fetch a stored verdict |
| GET | `/v1/analytics` | Critic scores and disagreement counts |
| GET | `/docs` | OpenAPI docs |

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

The tables above are from run `arbitration_run_20261205_201816` (started 2026-12-05).

## Limitations and next steps

The gain over the single judge is one case: 48/50 versus 47/50, difference +0.020, 95% CI (0.0, 0.06). That interval includes 0.0. Both sides scored 20/20 on clean outputs (0 false positives), 10/10 on factual errors, and 10/10 on logical errors. The only category split is incomplete answers, 8/10 versus 7/10.

On this set, any-critic-fails scored 1.0, which is higher than the adjudicator. The majority baseline scored 0.84. The 6 overrides all moved a wrong majority onto the label.

These are 50 constructed items, not a public benchmark set. The single judge uses the adjudicator's model, so the comparison is the pipeline against one combined prompt. Live API calls can still fall back to Ollama. This run disabled that fallback, so the numbers above are Groq only.

The pipeline used 5978 tokens per case against 1323 for the single judge (4.52x), and p50 latency was 2.97 s against 1.33 s (2.23x). p95 was 3.95 s against 1.84 s. Mean LLM calls were 4 against 1.

Next, add more labeled cases, particularly incomplete answers, before treating +0.020 as a stable gap. Repeat the any-critic-fails comparison on that larger set, because that rule won on these 50. Break token and latency cost out for the 18 disagreement cases versus the other 32, to see where the extra calls go.
