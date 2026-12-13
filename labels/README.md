# Rubric labels

`rubric_reference.jsonl`: 30 labels, one per (open item, model answer) pair: 15 items x 2 models.

**`label_source` is "reference labels generated with an LLM and spot-checked (not human)". These are NOT human labels.**
Rule used: pass only if every rubric point is met and there is no clear factual error.
Labelled from `llm-eval labelsheet` (rubric + answer). Caveat: I had already seen the
judge's reasons for its 5 failing verdicts before labelling, so the labels are not blind.
Agreement with the judge is therefore indicative only. Run `llm-eval agreement` to recompute.
