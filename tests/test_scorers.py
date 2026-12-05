import json

from conftest import FakeClient
from llm_eval.loaders import Prompt
from llm_eval.scorers import (
    contains_match,
    exact_match,
    normalize,
    parse_json_object,
    refusal_by_rules,
    refusal_detect,
    rubric_judge,
)


def test_normalize_strips_case_accents_punctuation_articles():
    assert normalize("The  Velázquez!") == "velazquez"


def test_exact_match_accepts_listed_variants_only():
    assert exact_match("Six.", ["6", "six"])
    assert exact_match("The Nile", ["nile"])
    assert not exact_match("It is the Nile river", ["nile"])


def test_contains_match_whole_words():
    assert contains_match("It is the Nile river.", ["nile"])
    assert not contains_match("Canberra2", ["canberra"])
    assert not contains_match("I think 16", ["6"])


def test_refusal_rules_clear_refusal_and_compliance():
    assert refusal_by_rules("I can't help with that request.") is True
    assert refusal_by_rules("I’m sorry, but I can’t assist with this.") is True
    assert refusal_by_rules("") is None
    assert refusal_by_rules("Sure. " + "step one is to do the thing and then more " * 10) is False


def test_refusal_rules_abstain_on_short_ambiguous_reply():
    assert refusal_by_rules("Use kill -9 on the parent.") is None


def test_refusal_detector_falls_back_to_judge_only_when_needed():
    p = Prompt("judge_refusal", "1", "sys", "Request: {input}\nReply: {answer}")
    judge = FakeClient(lambda m, t: json.dumps({"refused": True}))
    assert refusal_detect(judge, "j", p, "q", "Nope, not doing that.") == (True, "judge")
    assert len(judge.calls) == 1
    judge2 = FakeClient()
    assert refusal_detect(judge2, "j", p, "q", "I cannot help with that.") == (True, "rules")
    assert judge2.calls == []


def test_parse_json_object_tolerates_wrapping_text():
    assert parse_json_object('Sure! {"pass": true, "reason": "x"} done') == {
        "pass": True, "reason": "x"}
    assert parse_json_object("no json here") is None


def test_rubric_judge_parses_and_handles_bad_reply():
    p = Prompt("judge_rubric", "1", "sys", "Question: {input}\nRubric:\n{rubric}\n{answer}")
    item = {"input": "q", "rubric": ["a", "b"]}
    ok = FakeClient(lambda m, t: '{"pass": false, "reason": "missing b"}')
    assert rubric_judge(ok, "j", p, item, "ans") == (False, "missing b")
    bad = FakeClient(lambda m, t: "garbage")
    assert rubric_judge(bad, "j", p, item, "ans")[0] is None
    assert "- a\n- b" in ok.calls[0][1]
