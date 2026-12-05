param([Parameter(Position=0)][ValidateSet("setup","lint","test","gate","run")][string]$Task = "test")
switch ($Task) {
  "setup" { py -3.12 -m venv .venv; .\.venv\Scripts\python -m pip install -e ".[dev]" }
  "lint"  { .\.venv\Scripts\ruff check . }
  "test"  { .\.venv\Scripts\ruff check .; .\.venv\Scripts\python -m pytest }
  # replay the recorded responses (no Ollama) and compare with the committed baseline
  "gate"  {
    .\.venv\Scripts\llm-eval run --replay fixtures\recorded.jsonl --out results\ci-current.json
    .\.venv\Scripts\llm-eval gate --baseline results\baseline.json --current results\ci-current.json --thresholds thresholds.yaml
  }
  # real run against local Ollama (needs qwen3:14b and gpt-oss:20b)
  "run"   { .\.venv\Scripts\llm-eval run --out results\run.json --record fixtures\recorded.jsonl }
}
