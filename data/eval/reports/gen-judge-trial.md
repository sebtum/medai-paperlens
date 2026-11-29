# Judge trial: gemini-3.5-flash-lite with the grouped-markers rubric

All 3 trial replies could be read, so the judge prompt stays as it is. Every later counted verdict must carry the two hashes below.

The judge is an LLM (Gemini), checked only against Claude's ratings (also an LLM). The golden set is LLM-labelled (Claude), not human-verified. The trial only checks that replies can be read, not that the verdicts are right.

## The 3 trial answers

None of the three question ids is in the calibration sample (the 40 answers Claude rated), under any run.

| Run | Question | Question type | Reply read as a verdict |
|---|---|---|---|
| `v2_qwen3-0.6b` | q002 | factual | yes |
| `v2_qwen3-0.6b` | q048 | off_corpus | yes |
| `v2_qwen3-1.7b` | q006 | factual | yes |

Details: judged on 2026-11-27 with `python -m scripts.eval_generation judge --run <run> --questions <ids>`. 3 Gemini calls, 3 replies parsed as `JudgeVerdict`, 0 retries, 0 `judge_error`. The prompt did not change after the trial, so these 3 verdicts stay in the judgement files and count.

## Fixed settings

A hash is a short fingerprint of a text: if one character of the prompt changes, the hash changes.

| Setting | Value |
|---|---|
| Judge model | `gemini-3.5-flash-lite` |
| Temperature | 0.0 |
| Verdict schema version | 1 |
| Prompt template sha256 | `33d1e9869f5e969ad9b1ae9cccacebd32752540c90a852e7a6c831c90e2b1f17` |
| Judge config sha256 | `63c235df2eb79584a9807fa41c06cd99b1cb3a99b6138f2fa7a6407fe9629d21` |

Sentence added to the rubric, in the `citations_correct` question:

> Markers grouped at the end of a paragraph count for every sentence in that paragraph.

Details: both hashes are the ones stored in the judgement files (`meta.prompt_sha256`, `meta.config_sha256`, and `config_sha256` on every line). The config hash covers the prompt text, model, temperature, schema version and verdict schema. Both are pinned in `tests/test_eval_judge.py`. The older trial verdicts (prompt sha256 `e06609722ea4...`, config sha256 `a9d062cc02f1...`) were made without the sentence; they were removed and do not count.
