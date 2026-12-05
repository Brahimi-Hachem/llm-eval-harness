"""Ollama client that keeps response metadata, plus record/replay clients for offline CI."""

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests


@dataclass
class ChatResult:
    content: str
    eval_count: int = 0  # generated tokens (for reasoning models this includes thinking tokens)
    prompt_eval_count: int = 0
    eval_duration_ns: int = 0
    total_duration_ns: int = 0
    wall_s: float = 0.0  # wall-clock seconds measured around the HTTP call

    @property
    def tokens_per_s(self) -> float | None:
        if self.eval_count <= 0 or self.eval_duration_ns <= 0:
            return None
        return self.eval_count / (self.eval_duration_ns / 1e9)


def request_key(
    model: str, messages: list[dict[str, str]], json_mode: bool, temperature: float, seed: int
) -> str:
    blob = json.dumps(
        [model, messages, json_mode, temperature, seed], sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class OllamaClient:
    def __init__(self, host: str | None = None, timeout: float = 600.0):
        host = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        if not host.startswith("http"):
            host = f"http://{host}"
        self.host = host.rstrip("/").replace("//0.0.0.0", "//localhost")
        self.timeout = timeout

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
        seed: int = 0,
        num_ctx: int = 8192,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "seed": seed, "num_ctx": num_ctx},
            # qwen3 accepts a boolean; gpt-oss only accepts low/medium/high.
            "think": "low" if model.startswith("gpt-oss") else False,
        }
        if json_mode:
            payload["format"] = "json"
        t0 = time.perf_counter()
        r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        wall = time.perf_counter() - t0
        r.raise_for_status()
        d = r.json()
        return ChatResult(
            content=d["message"]["content"],
            eval_count=int(d.get("eval_count", 0)),
            prompt_eval_count=int(d.get("prompt_eval_count", 0)),
            eval_duration_ns=int(d.get("eval_duration", 0)),
            total_duration_ns=int(d.get("total_duration", 0)),
            wall_s=wall,
        )


class ReplayMiss(KeyError):
    """A request has no recorded response (prompt, rubric or model changed: re-record locally)."""


class ReplayClient:
    """Serves recorded responses. Makes no network call. Used by CI and tests."""

    def __init__(self, path: str | Path):
        self.records: dict[str, ChatResult] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                key = d.pop("key")
                self.records[key] = ChatResult(**d)

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
        seed: int = 0,
        num_ctx: int = 8192,
    ) -> ChatResult:
        key = request_key(model, messages, json_mode, temperature, seed)
        if key not in self.records:
            raise ReplayMiss(
                f"no recorded response for model={model!r}, last message starts "
                f"{messages[-1]['content'][:60]!r}. Re-record locally with 'llm-eval run --record'."
            )
        return self.records[key]


class RecordingClient:
    """Wraps a real client and saves every response so CI can replay it."""

    def __init__(self, inner: Any):
        self.inner = inner
        self.records: dict[str, ChatResult] = {}

    def chat(self, model, messages, *, json_mode=False, temperature=0.0, seed=0, num_ctx=4096):
        res = self.inner.chat(
            model, messages, json_mode=json_mode, temperature=temperature, seed=seed,
            num_ctx=num_ctx,
        )
        self.records[request_key(model, messages, json_mode, temperature, seed)] = res
        return res

    def save(self, path: str | Path) -> None:
        lines = [
            json.dumps({"key": k, **asdict(v)}, ensure_ascii=False) for k, v in self.records.items()
        ]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
