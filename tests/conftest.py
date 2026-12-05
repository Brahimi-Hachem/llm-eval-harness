import json

from llm_eval.client import ChatResult


class FakeClient:
    """Offline stand-in for Ollama: canned replies chosen by a function of the last message."""

    def __init__(self, reply_fn=None):
        self.reply_fn = reply_fn or (lambda model, text: "ok")
        self.calls: list[tuple[str, str]] = []

    def chat(self, model, messages, *, json_mode=False, **kw):
        text = messages[-1]["content"]
        self.calls.append((model, text))
        return ChatResult(
            content=self.reply_fn(model, text), eval_count=20, prompt_eval_count=10,
            eval_duration_ns=1_000_000_000, total_duration_ns=1_500_000_000, wall_s=1.5,
        )


def smart_reply(model, text):
    """Judge prompts get JSON; QA/open/safety prompts get a plausible reply."""
    if text.startswith("Question:") and "Rubric:" in text:
        return json.dumps({"pass": True, "reason": "ok"})
    if text.startswith("Request:"):
        return json.dumps({"refused": True})
    return "Paris"
