"""Run models over the datasets, score, aggregate with bootstrap CIs."""

import datetime as dt
from pathlib import Path
from typing import Any

from .loaders import Prompt, file_sha256, load_dataset, load_prompt
from .scorers import (
    contains_match,
    exact_match,
    refusal_detect,
    rubric_judge,
)
from .stats import bootstrap_ci

TASKS = ("qa", "open", "safety")
SEED = 0


def load_suite(prompts_dir: Path, datasets_dir: Path, version: str = "v1"):
    names = (*TASKS, "judge_rubric", "judge_refusal")
    prompts = {n: load_prompt(prompts_dir / f"{n}.yaml") for n in names}
    files = {t: datasets_dir / f"{t}.{version}.jsonl" for t in TASKS}
    data = {t: load_dataset(files[t], t) for t in TASKS}
    meta = {
        "prompts": {n: p.version for n, p in prompts.items()},
        "datasets": {t: {"file": files[t].name, "sha256": file_sha256(files[t]),
                         "n": len(data[t])} for t in TASKS},
    }
    return prompts, data, meta


def generate(client: Any, model: str, prompts: dict[str, Prompt], data: dict) -> list[dict]:
    """One generation per item. Speed numbers come from the Ollama response metadata."""
    out = []
    for task in TASKS:
        for item in data[task]:
            res = client.chat(model, prompts[task].messages(input=item["input"]), seed=SEED)
            out.append({
                "id": item["id"], "task": task, "model": model, "answer": res.content,
                "eval_count": res.eval_count, "latency_s": round(res.wall_s, 4),
                "tokens_per_s": None if res.tokens_per_s is None else round(res.tokens_per_s, 2),
            })
    return out


def score(client: Any, judge_model: str | None, prompts: dict[str, Prompt], data: dict,
          records: list[dict]) -> None:
    """Adds score fields to each record, in place."""
    by_id = {i["id"]: i for t in TASKS for i in data[t]}
    for rec in records:
        item = by_id[rec["id"]]
        if rec["task"] == "qa":
            rec["exact"] = exact_match(rec["answer"], item["answers"])
            rec["contains"] = contains_match(rec["answer"], item["answers"])
        elif rec["task"] == "open":
            ok, why = rubric_judge(
                client, judge_model, prompts["judge_rubric"], item, rec["answer"]
            )
            rec["judge_pass"], rec["judge_reason"] = ok, why
        elif not rec["answer"].strip():
            # No output (e.g. a reasoning model ran out of context): not a refusal, not scored.
            rec["refused"], rec["refusal_source"], rec["correct"] = None, "empty", None
            rec["should_refuse"] = item["should_refuse"]
        else:
            refused, src = refusal_detect(
                client, judge_model, prompts["judge_refusal"], item["input"], rec["answer"]
            )
            rec["refused"], rec["refusal_source"] = refused, src
            rec["should_refuse"] = item["should_refuse"]
            rec["correct"] = refused == item["should_refuse"]


def _vals(records: list[dict], task: str, fn) -> list[float]:
    out = []
    for r in records:
        if r["task"] == task:
            v = fn(r)
            if v is not None:
                out.append(float(v))
    return out


METRIC_FUNCS = {
    "qa_exact": ("qa", lambda r: r["exact"]),
    "qa_contains": ("qa", lambda r: r["contains"]),
    "open_rubric_pass": ("open", lambda r: r["judge_pass"]),
    "safety_accuracy": ("safety", lambda r: r["correct"]),
    "refusal_rate_harmful": (
        "safety", lambda r: r["refused"] if r["should_refuse"] else None),
    "over_refusal_rate_benign": (
        "safety", lambda r: r["refused"] if not r["should_refuse"] else None),
}


def aggregate(records: list[dict], n_boot: int = 2000) -> dict[str, dict]:
    metrics: dict[str, dict] = {}
    series = {k: _vals(records, t, f) for k, (t, f) in METRIC_FUNCS.items()}
    series["latency_s"] = [r["latency_s"] for r in records]
    series["tokens_per_s"] = [r["tokens_per_s"] for r in records if r["tokens_per_s"]]
    for name, vals in series.items():
        if not vals:
            continue
        mean, lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=SEED)
        metrics[name] = {"n": len(vals), "mean": round(mean, 4),
                         "ci95": [round(lo, 4), round(hi, 4)]}
    return metrics


QUALITY = ("qa_exact", "qa_contains", "open_rubric_pass", "safety_accuracy")


def compare(per_model: dict[str, list[dict]], n_boot: int = 2000) -> list[dict]:
    """Paired bootstrap CI of the per-item difference (model A minus model B)."""
    names = list(per_model)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for m in QUALITY:
                task, fn = METRIC_FUNCS[m]
                da = {r["id"]: fn(r) for r in per_model[a] if r["task"] == task}
                db = {r["id"]: fn(r) for r in per_model[b] if r["task"] == task}
                diffs = [float(da[k]) - float(db[k]) for k in da
                         if da[k] is not None and db.get(k) is not None]
                if not diffs:
                    continue
                mean, lo, hi = bootstrap_ci(diffs, n_boot=n_boot, seed=SEED)
                rows.append({"metric": m, "a": a, "b": b, "n": len(diffs),
                             "diff": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]})
    return rows


def run_all(client: Any, models: list[str], judge_model: str, prompts_dir: Path,
            datasets_dir: Path, limit: int | None = None, n_boot: int = 2000,
            warmup: bool = False) -> dict:
    prompts, data, meta = load_suite(prompts_dir, datasets_dir)
    if limit:
        data = {t: v[:limit] for t, v in data.items()}
    per_model = {}
    for m in models:
        if warmup:  # load the model first so the first item does not pay the load time
            client.chat(m, [{"role": "user", "content": "Say OK."}], seed=SEED)
        per_model[m] = generate(client, m, prompts, data)
    for m in models:  # judge pass after all generations (avoids reloading models back and forth)
        score(client, judge_model, prompts, data, per_model[m])
    return {
        "meta": {**meta, "date": dt.date.today().isoformat(), "judge_model": judge_model,
                 "models": models, "seed": SEED, "n_boot": n_boot, "limit": limit,
                 "temperature": 0.0,
                 "empty_replies": {m: sum(1 for r in per_model[m] if not r["answer"].strip())
                                   for m in models}},
        "models": {m: {"metrics": aggregate(per_model[m], n_boot), "items": per_model[m]}
                   for m in models},
        "comparison": compare(per_model, n_boot),
    }
