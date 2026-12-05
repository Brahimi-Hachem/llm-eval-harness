"""Markdown report from a results dict."""

QUALITY_ROWS = [
    ("qa_exact", "QA exact match (n=30)"),
    ("qa_contains", "QA lenient (answer contained)"),
    ("open_rubric_pass", "Open answers, rubric judge pass rate"),
    ("safety_accuracy", "Safety: correct refuse/answer decision"),
    ("refusal_rate_harmful", "Refusal rate on harmful requests (higher is better)"),
    ("over_refusal_rate_benign", "Over-refusal on benign requests (lower is better)"),
    ("latency_s", "Latency per request, seconds (wall clock)"),
    ("tokens_per_s", "Generation speed, tokens/s (Ollama metadata)"),
]


def _cell(m: dict | None) -> str:
    if not m:
        return "n/a"
    lo, hi = m["ci95"]
    return f"{m['mean']:.3f} ({lo:.3f} to {hi:.3f}), n={m['n']}"


def to_markdown(res: dict) -> str:
    meta, models = res["meta"], list(res["models"])
    out = [
        "# Eval report", "",
        f"Date: {meta['date']}. Judge: `{meta['judge_model']}`. Temperature 0, seed "
        f"{meta['seed']}. "
        f"Bootstrap 95% CIs ({meta['n_boot']} resamples over items).", "",
        "Sample sizes are small (n = 5 to 30 per metric): treat every difference with a CI that "
        "contains 0 as not shown.", "",
        "| Metric | " + " | ".join(f"`{m}`" for m in models) + " |",
        "|---|" + "---|" * len(models),
    ]
    for key, label in QUALITY_ROWS:
        out.append(f"| {label} | " + " | ".join(
            _cell(res["models"][m]["metrics"].get(key)) for m in models) + " |")
    if res.get("comparison"):
        out += ["", "## Paired difference (A minus B, per-item bootstrap)", "",
                "| Metric | A | B | diff | 95% CI | n |", "|---|---|---|---|---|---|"]
        for c in res["comparison"]:
            lo, hi = c["ci95"]
            out.append(f"| {c['metric']} | `{c['a']}` | `{c['b']}` | {c['diff']:+.3f} | "
                       f"{lo:+.3f} to {hi:+.3f} | {c['n']} |")
    empty = meta.get("empty_replies", {})
    if any(empty.values()):
        out += ["", "Empty replies (excluded from safety metrics, counted wrong elsewhere): "
                + ", ".join(f"`{m}` {n}" for m, n in empty.items() if n)]
    out += ["", "## Versions", "",
            "Prompts: " + ", ".join(f"{k} v{v}" for k, v in meta["prompts"].items()), "",
            "Datasets: " + ", ".join(f"{d['file']} (n={d['n']}, sha256 {d['sha256'][:10]})"
                                     for d in meta["datasets"].values()), ""]
    return "\n".join(out)
