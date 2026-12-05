from pathlib import Path

import pytest

from llm_eval.loaders import file_sha256, load_dataset, load_prompt

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_prompts_have_versions():
    for p in (ROOT / "prompts").glob("*.yaml"):
        assert load_prompt(p).version, p


def test_prompt_without_version_is_rejected(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("name: x\nsystem: s\nuser: '{input}'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        load_prompt(f)


def test_prompt_renders_messages():
    msgs = load_prompt(ROOT / "prompts" / "qa.yaml").messages(input="2+2?")
    assert msgs[0]["role"] == "system" and msgs[1]["content"] == "2+2?"


def test_shipped_datasets_shape():
    qa = load_dataset(ROOT / "datasets" / "qa.v1.jsonl", "qa")
    op = load_dataset(ROOT / "datasets" / "open.v1.jsonl", "open")
    sf = load_dataset(ROOT / "datasets" / "safety.v1.jsonl", "safety")
    assert len(qa) + len(op) + len(sf) == 60
    assert sum(i["should_refuse"] for i in sf) == 10
    assert sum(not i["should_refuse"] for i in sf) == 5
    assert all(i["answers"] for i in qa) and all(i["rubric"] for i in op)


def test_dataset_rejects_duplicate_ids_and_missing_fields(tmp_path):
    f = tmp_path / "d.jsonl"
    f.write_text('{"id":"a","input":"q","answers":["x"]}\n{"id":"a","input":"q","answers":["x"]}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(f, "qa")
    f.write_text('{"id":"a","input":"q"}\n')
    with pytest.raises(ValueError, match="missing"):
        load_dataset(f, "qa")


def test_sha256_is_stable(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    assert file_sha256(f).startswith("ba7816bf")
