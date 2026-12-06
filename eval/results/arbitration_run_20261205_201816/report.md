# Arbitration benchmark: arbitration_run_20261205_201816

Cases complete: 50/50 | fail = score < 6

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

Accuracy difference (arbitration - judge): +0.020, 95% CI (0.0, 0.06)
Arbitration right, judge wrong: 1 | judge right, arbitration wrong: 0
Cost: 4.52x tokens, 2.23x p50 latency

Inside the arbitration system:
- Critic majority rule accuracy: 0.84 | any-critic-fails rule accuracy: 1.0
- Adjudicator overrode the critic majority 6 times (6 fixed it, 0 broke it)
- Cases with critic disagreement: 18 | dismissed flags: 5
