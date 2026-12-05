"""Regression gate: compare a current results JSON with a committed baseline."""

import json
from pathlib import Path

import yaml


def load_thresholds(path: str | Path) -> dict:
    t = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("max_drop", "metrics"):
        if key not in t:
            raise ValueError(f"thresholds file missing {key!r}")
    t.setdefault("min_absolute", {})
    return t


def check_gate(baseline: dict, current: dict, thresholds: dict) -> list[str]:
    """Returns a list of failure messages. Empty list = gate passes."""
    failures: list[str] = []
    max_drop = float(thresholds["max_drop"])
    floors = thresholds.get("min_absolute", {})
    for model, base in baseline["models"].items():
        cur = current["models"].get(model)
        if cur is None:
            failures.append(f"{model}: missing from current results")
            continue
        for metric in thresholds["metrics"]:
            b = base["metrics"].get(metric)
            c = cur["metrics"].get(metric)
            if b is None:
                continue  # not in the baseline, nothing to compare with
            if c is None:
                failures.append(f"{model}: metric {metric} missing from current results")
                continue
            if c["mean"] < b["mean"] - max_drop - 1e-9:
                failures.append(
                    f"{model}: {metric} dropped {b['mean']:.3f} -> {c['mean']:.3f} "
                    f"(allowed drop {max_drop:.2f})"
                )
            floor = floors.get(metric)
            if floor is not None and c["mean"] < float(floor):
                failures.append(f"{model}: {metric} {c['mean']:.3f} is below floor {floor}")
    return failures


def run_gate(baseline_path: str, current_path: str, thresholds_path: str) -> list[str]:
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    current = json.loads(Path(current_path).read_text(encoding="utf-8"))
    return check_gate(baseline, current, load_thresholds(thresholds_path))
