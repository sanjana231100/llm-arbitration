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

A multi-agent system that takes any LLM-generated output, routes it to three specialized critic agents running on different model architectures, detects disagreements between critics, and synthesizes a confidence-scored verdict with confirmed issues, dismissed flags, and inline annotations.

## Architecture

Three critic agents run in parallel via LangGraph fan-out, each evaluating a different dimension:

| Agent | Model | Dimension |
|---|---|---|
| Factual Accuracy Critic | GPT-OSS 120B (Groq) | Verifiable claims |
| Logical Consistency Critic | Qwen3.8 27B (Groq) | Reasoning validity |
| Completeness Critic | GPT-OSS 20B (Groq) | Coverage gaps |
| Adjudicator | GPT-OSS 120B (Groq) | Conflict resolution |

The adjudicator receives all three reports plus detected disagreements and synthesizes a final verdict with an overall quality score, confidence level, confirmed issues, and dismissed flags.

## Stack

| Component | Tool |
|---|---|
| Agent framework | LangGraph |
| LLM inference | Groq API |
| Structured outputs | Pydantic + instructor |
| REST API | FastAPI + OpenAPI |
| UI | Streamlit |
| MCP tool server | mcp Python library |
| Local inference fallback | Ollama |
| Audit trail | SQLite |
| Experiment tracking | W&B |
| Deployment | Docker + HuggingFace Spaces |

## Verdict structure

Every arbitration produces:
- Overall quality score (1-10)
- Confidence level (low, medium, high)
- Confirmed issues with exact quote, severity, evidence, and which critics flagged it
- Dismissed flags with adjudicator reasoning
- One paragraph summary

## Benchmark

Compared against a single LLM judge (GPT-OSS 120B with one combined prompt) on a 50-case labeled set in `eval/benchmark_cases.json`: 20 correct answers, and 10 each with a planted factual error, logical error, or missing part of the answer. A case counts as a fail when its score is below 6.

| Metric | Arbitration | Single judge |
|---|---|---|
| Accuracy | 0.96 | 0.94 |
| Recall on flawed outputs | 0.933 | 0.9 |
| False alarms on correct outputs | 0/20 | 0/20 |
| Planted span localized | 20/20 | 20/20 |
| Latency p50 | 2.97 s | 1.33 s |
| Tokens per case | 5,978 | 1,323 |

- Both systems caught every factual and logical error. The only difference came from incomplete answers (8/10 vs 7/10), and the accuracy gap is not statistically significant (95% CI 0.00 to 0.06).
- Inside the system, a plain majority vote of the critics scored 0.84. The adjudicator overrode the majority 6 times and was right all 6 times.
- Arbitration costs 4.52x the tokens and 2.23x the p50 latency of a single judge.

Full results: `eval/results/arbitration_run_20261205_201816/report.md`. To rerun:

```bash
python eval/run_benchmark.py --fresh --pace 60
```

The benchmark disables the Ollama fallback so every score comes from the Groq models listed above.

## MCP tool server

The arbitration engine is exposed as an MCP-compatible tool server. Claude Desktop and Cursor can call it natively:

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

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | /v1/arbitrate | Arbitrate a single LLM output |
| POST | /v1/arbitrate/batch | Arbitrate multiple outputs |
| GET | /v1/arbitrations/{id} | Retrieve a past verdict |
| GET | /v1/analytics | Critic behavior stats |
| GET | /docs | Interactive OpenAPI documentation |

These routes are the FastAPI app. Locally that is uvicorn on port 8000. On the Hugging Face Space, `start.sh` starts that API on port 8000 and Streamlit on port 7860. The Space publishes 7860 (`app_port` above), so the public app is the Streamlit UI. The UI calls the API at `http://localhost:8000` inside the container.

## Local setup

```bash
git clone https://github.com/sanjana231100/llm-arbitration
cd llm-arbitration
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# add GROQ_API_KEY to .env

# terminal 1 - API
uvicorn api.main:app --reload --port 8000

# terminal 2 - UI
streamlit run ui/app.py

# terminal 3 - MCP server
python mcp_server/server.py
```

## Docker

```bash
touch arbitration_audit.db
docker compose up
```

Compose bind-mounts `arbitration_audit.db`. The API creates the schema on startup. Touch the file first on a fresh clone so Docker mounts a file instead of creating a directory.

## W&B analytics

Tracks across arbitrations:
- Critic score distributions
- Disagreement rates between critics
- Which critic flags the most issues
- Confidence level distribution over time
