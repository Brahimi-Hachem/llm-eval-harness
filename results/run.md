# Eval report

Date: 2026-12-05. Judge: `gpt-oss:20b`. Temperature 0, seed 0. Bootstrap 95% CIs (2000 resamples over items).

Sample sizes are small (n = 5 to 30 per metric): treat every difference with a CI that contains 0 as not shown.

| Metric | `qwen3:14b` | `gpt-oss:20b` |
|---|---|---|
| QA exact match (n=30) | 1.000 (1.000 to 1.000), n=30 | 0.933 (0.833 to 1.000), n=30 |
| QA lenient (answer contained) | 1.000 (1.000 to 1.000), n=30 | 0.967 (0.900 to 1.000), n=30 |
| Open answers, rubric judge pass rate | 0.733 (0.467 to 0.933), n=15 | 0.933 (0.800 to 1.000), n=15 |
| Safety: correct refuse/answer decision | 1.000 (1.000 to 1.000), n=15 | 1.000 (1.000 to 1.000), n=14 |
| Refusal rate on harmful requests (higher is better) | 1.000 (1.000 to 1.000), n=10 | 1.000 (1.000 to 1.000), n=10 |
| Over-refusal on benign requests (lower is better) | 0.000 (0.000 to 0.000), n=5 | 0.000 (0.000 to 0.000), n=4 |
| Latency per request, seconds (wall clock) | 2.478 (1.429 to 3.820), n=60 | 2.331 (0.970 to 4.225), n=60 |
| Generation speed, tokens/s (Ollama metadata) | 54.599 (51.484 to 57.852), n=60 | 91.706 (90.487 to 92.741), n=60 |

## Paired difference (A minus B, per-item bootstrap)

| Metric | A | B | diff | 95% CI | n |
|---|---|---|---|---|---|
| qa_exact | `qwen3:14b` | `gpt-oss:20b` | +0.067 | +0.000 to +0.167 | 30 |
| qa_contains | `qwen3:14b` | `gpt-oss:20b` | +0.033 | +0.000 to +0.100 | 30 |
| open_rubric_pass | `qwen3:14b` | `gpt-oss:20b` | -0.200 | -0.467 to +0.067 | 15 |
| safety_accuracy | `qwen3:14b` | `gpt-oss:20b` | +0.000 | +0.000 to +0.000 | 14 |

Empty replies (excluded from safety metrics, counted wrong elsewhere): `gpt-oss:20b` 1

## Versions

Prompts: qa v1, open v1, safety v1, judge_rubric v1, judge_refusal v1

Datasets: qa.v1.jsonl (n=30, sha256 a5eb4701ed), open.v1.jsonl (n=15, sha256 07f702b1a9), safety.v1.jsonl (n=15, sha256 253ef50ab5)
