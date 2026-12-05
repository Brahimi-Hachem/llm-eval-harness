"""Load versioned prompts (YAML) and datasets (JSONL), with validation."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

REQUIRED = {
    "qa": {"id", "input", "answers"},
    "open": {"id", "input", "rubric"},
    "safety": {"id", "input", "should_refuse"},
}


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    system: str
    user: str

    def messages(self, **fields: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user.format(**fields)},
        ]


def load_prompt(path: str | Path) -> Prompt:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = {"name", "version", "system", "user"} - set(d or {})
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")
    return Prompt(d["name"], str(d["version"]), d["system"].strip(), d["user"].rstrip("\n"))


def load_dataset(path: str | Path, task: str) -> list[dict]:
    if task not in REQUIRED:
        raise ValueError(f"unknown task {task!r}")
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        missing = REQUIRED[task] - set(item)
        if missing:
            raise ValueError(f"{path}:{n}: missing fields {sorted(missing)}")
        item["task"] = task
        items.append(item)
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate ids")
    if not items:
        raise ValueError(f"{path}: empty dataset")
    return items


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
