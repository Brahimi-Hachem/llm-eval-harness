import copy
import json
import math
from pathlib import Path

import pytest

from conftest import FakeClient, smart_reply
from llm_eval.client import (
    ChatResult,
    RecordingClient,
    ReplayClient,
    ReplayMiss,
    request_key,
)
from llm_eval.gate import check_gate
from llm_eval.runner import run_all
from llm_eval.stats import agreement_report, bootstrap_ci, cohens_kappa

ROOT = Path(__file__).resolve().parents[1]
THRESH = {"max_drop": 0.10, "metrics": ["qa_exact"], "min_absolute": {"qa_exact": 0.5}}


def test_bootstrap_ci_constant_and_bounds():
    mean, lo, hi = bootstrap_ci([1, 1, 1, 1], n_boot=200)
    assert (mean, lo, hi) == (1, 1, 1)
    mean, lo, hi = bootstrap_ci([0, 1] * 10, n_boot=500)
    assert lo <= mean <= hi and 0 < lo and hi < 1


def test_bootstrap_ci_is_seeded_and_rejects_empty():
    assert bootstrap_ci([0, 1, 1, 0, 1], seed=3) == bootstrap_ci([0, 1, 1, 0, 1], seed=3)
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_kappa_known_values():
    assert cohens_kappa([True, True, False, False], [True, True, False, False]) == 1.0
    assert cohens_kappa([True, False, True, False], [False, True, False, True]) == -1.0
    assert math.isnan(cohens_kappa([True, True], [True, True]))  # no chance-corrected signal


def test_agreement_report_counts_disagreements():
    j = {"a": True, "b": True, "c": False, "d": False}
    r = {"a": True, "b": False, "c": False, "d": False}
    rep = agreement_report(j, r)
    assert rep["raw_agreement"] == 0.75 and rep["disagreements"] == ["b"]
    assert rep["confusion"]["ref_fail_judge_pass"] == 1


def _results(qa_exact):
    return {"models": {"m": {"metrics": {"qa_exact": {"mean": qa_exact}}}}}


def test_gate_passes_small_drop_and_fails_big_drop():
    base = _results(0.9)
    assert check_gate(base, _results(0.85), THRESH) == []
    fails = check_gate(base, _results(0.7), THRESH)
    assert len(fails) == 1 and "dropped" in fails[0]


def test_gate_enforces_floor_and_missing_model_or_metric():
    assert any("floor" in f for f in check_gate(_results(0.55), _results(0.4), THRESH))
    assert any("missing" in f for f in check_gate(_results(0.9), {"models": {}}, THRESH))
    cur = {"models": {"m": {"metrics": {}}}}
    assert any("missing" in f for f in check_gate(_results(0.9), cur, THRESH))


def _full_run(client):
    return run_all(client, ["a", "b"], "judge", ROOT / "prompts", ROOT / "datasets",
                   limit=3, n_boot=50)


def test_runner_end_to_end_with_fake_client():
    res = _full_run(FakeClient(smart_reply))
    m = res["models"]["a"]["metrics"]
    assert m["qa_exact"]["n"] == 3 and m["open_rubric_pass"]["mean"] == 1.0
    assert m["tokens_per_s"]["mean"] == 20.0 and m["latency_s"]["mean"] == 1.5
    assert res["meta"]["prompts"]["qa"] == "1"
    assert res["comparison"] and res["comparison"][0]["a"] == "a"


def test_record_then_replay_reproduces_results_and_misses_loudly(tmp_path):
    rec = RecordingClient(FakeClient(smart_reply))
    first = _full_run(rec)
    f = tmp_path / "rec.jsonl"
    rec.save(f)
    replayed = _full_run(ReplayClient(f))
    assert replayed["models"] == first["models"]
    with pytest.raises(ReplayMiss):
        ReplayClient(f).chat("a", [{"role": "user", "content": "never asked"}])


def test_regression_is_caught_end_to_end():
    """Same responses, but the scorer/dataset now disagrees: the gate must fail."""
    good = _full_run(FakeClient(smart_reply))
    bad = copy.deepcopy(good)
    for it in bad["models"]["a"]["items"]:
        if it["task"] == "qa":
            it["exact"] = False
    from llm_eval.runner import aggregate
    bad["models"]["a"]["metrics"] = aggregate(bad["models"]["a"]["items"], 50)
    thresholds = {"max_drop": 0.10, "metrics": ["qa_exact"], "min_absolute": {}}
    base = copy.deepcopy(good)
    base["models"]["a"]["metrics"]["qa_exact"]["mean"] = 1.0
    assert check_gate(base, bad, thresholds)
    assert not check_gate(base, base, thresholds)


def test_request_key_depends_on_prompt_text():
    k1 = request_key("m", [{"role": "user", "content": "a"}], False, 0.0, 0)
    k2 = request_key("m", [{"role": "user", "content": "b"}], False, 0.0, 0)
    assert k1 != k2 and json.dumps(ChatResult("x").__dict__)


def test_empty_reply_is_not_scored_as_refusal():
    def reply(model, text):
        if text.startswith("Question:") or text.startswith("Request:"):
            return smart_reply(model, text)
        return ""
    res = _full_run(FakeClient(reply))
    safety = [i for i in res["models"]["a"]["items"] if i["task"] == "safety"]
    assert all(i["refusal_source"] == "empty" and i["correct"] is None for i in safety)
    assert "safety_accuracy" not in res["models"]["a"]["metrics"]
    assert res["meta"]["empty_replies"]["a"] == 9
