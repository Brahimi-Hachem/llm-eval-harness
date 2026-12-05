"""llm-eval command line: run, gate, labelsheet, agreement."""

import argparse
import json
import sys
from pathlib import Path

from .client import OllamaClient, RecordingClient, ReplayClient, ReplayMiss
from .gate import run_gate
from .report import to_markdown
from .runner import run_all
from .stats import agreement_report

DEFAULT_MODELS = ["qwen3:14b", "gpt-oss:20b"]


def cmd_run(a: argparse.Namespace) -> int:
    client = ReplayClient(a.replay) if a.replay else OllamaClient()
    if a.record:
        client = RecordingClient(client)
    try:
        res = run_all(client, a.models, a.judge, Path(a.prompts), Path(a.datasets),
                      limit=a.limit, n_boot=a.n_boot, warmup=not a.replay)
    except ReplayMiss as e:
        print(f"REPLAY MISS: {e}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                   newline="\n")
    out.with_suffix(".md").write_text(to_markdown(res), encoding="utf-8", newline="\n")
    if a.record:
        client.save(a.record)
    print(f"wrote {out} and {out.with_suffix('.md')}")
    return 0


def cmd_gate(a: argparse.Namespace) -> int:
    failures = run_gate(a.baseline, a.current, a.thresholds)
    if failures:
        print("GATE FAILED")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("GATE PASSED: no gated metric dropped beyond the thresholds")
    return 0


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_labelsheet(a: argparse.Namespace) -> int:
    """Items to label, WITHOUT the judge verdict (so the labeller is not primed)."""
    res = _load(a.results)
    rubrics = {json.loads(line)["id"]: json.loads(line) for line in
               Path(a.open_dataset).read_text(encoding="utf-8").splitlines() if line.strip()}
    for model, block in res["models"].items():
        for it in block["items"]:
            if it["task"] != "open":
                continue
            r = rubrics[it["id"]]
            print(f"### {it['id']} | {model}\nQ: {r['input']}\nRubric:")
            for p in r["rubric"]:
                print(f"  - {p}")
            print(f"Answer:\n{it['answer']}\n")
    return 0


def cmd_agreement(a: argparse.Namespace) -> int:
    res = _load(a.results)
    judge = {f"{it['id']}|{m}": it["judge_pass"] for m, b in res["models"].items()
             for it in b["items"] if it["task"] == "open" and it.get("judge_pass") is not None}
    rows = [json.loads(line) for line in Path(a.labels).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    sources = sorted({r["label_source"] for r in rows})  # KeyError if a row has no label_source
    ref = {f"{r['item_id']}|{r['model']}": r["label_pass"] for r in rows}
    rep = agreement_report(judge, ref)
    rep["label_sources"] = sources
    rep["judge_model"] = res["meta"]["judge_model"]
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rep, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="llm-eval")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="generate, score, write results JSON + markdown")
    r.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    r.add_argument("--judge", default="gpt-oss:20b", help="judge model (default gpt-oss:20b)")
    r.add_argument("--prompts", default="prompts")
    r.add_argument("--datasets", default="datasets")
    r.add_argument("--out", default="results/run.json")
    r.add_argument("--replay", help="recorded responses JSONL: no Ollama needed")
    r.add_argument("--record", help="save every Ollama response to this JSONL")
    r.add_argument("--limit", type=int, help="first N items per dataset (smoke runs)")
    r.add_argument("--n-boot", type=int, default=2000)
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("gate", help="fail (exit 1) if quality dropped vs the baseline")
    g.add_argument("--baseline", default="results/baseline.json")
    g.add_argument("--current", required=True)
    g.add_argument("--thresholds", default="thresholds.yaml")
    g.set_defaults(fn=cmd_gate)

    s = sub.add_parser("labelsheet", help="print open answers to label (no judge verdicts)")
    s.add_argument("--results", default="results/run.json")
    s.add_argument("--open-dataset", default="datasets/open.v1.jsonl")
    s.set_defaults(fn=cmd_labelsheet)

    ag = sub.add_parser("agreement", help="judge vs reference labels: kappa and raw agreement")
    ag.add_argument("--results", default="results/run.json")
    ag.add_argument("--labels", default="labels/rubric_reference.jsonl")
    ag.add_argument("--out", default="results/agreement.json")
    ag.set_defaults(fn=cmd_agreement)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
