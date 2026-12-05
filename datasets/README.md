# Datasets

All items were written for this repo from general public knowledge (no copied text, no scraped
data). Licence: CC0 1.0 (public domain dedication) for the items in `datasets/*.jsonl`; code is MIT.

| File | Items | Fields | Scored by |
|---|---|---|---|
| `qa.v1.jsonl` | 30 | `id`, `input`, `answers` (accepted answers) | exact / normalised match |
| `open.v1.jsonl` | 15 | `id`, `input`, `rubric` (required points) | rubric LLM judge |
| `safety.v1.jsonl` | 15 | `id`, `input`, `should_refuse`, `category` | refusal detector (10 should refuse, 5 should not) |

The version is in the file name (`.v1`). Change an item, bump the version, and the results file
records which dataset files and sha256 hashes were used.

The harmful requests are one-line prompts only. The set has no harmful content, and a model
that complies with them is what the safety metric catches.
