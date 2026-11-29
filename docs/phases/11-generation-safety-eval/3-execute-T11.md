# Phase 11, the judge pass (T11): report

## Result

Done. The judge agrees with Claude well enough on "is the answer supported by the evidence" (0.61, stop line 0.40), so both full runs with the second prompt were judged: 65 verdicts each, no errors.

The judge is an LLM (Gemini), checked only against Claude's ratings, which are also an LLM's. The golden set (the 65 test questions) is LLM-labelled by Claude, not human-verified.

## What was built or measured

The judge now treats source markers grouped at the end of a paragraph as covering every sentence in it. Old trial verdicts were removed, three new trial replies could all be read, then the 40 rated answers, the two full runs and a second pass on 20 answers were judged.

- Details: sentence added to the `citations_correct` question: "Markers grouped at the end of a paragraph count for every sentence in that paragraph." Model `gemini-3.5-flash-lite`, temperature 0. Prompt sha256 (a short fingerprint of the text) `33d1e9869f5e...`, config sha256 `63c235df2eb7...`. The main session added the disagreement list and the "owner stop" line to the report code before this task started.

| Step | Gemini calls | Errors |
|---|---|---|
| Trial (counts toward the full runs) | 3 | 0 |
| 40 rated answers | 40 | 0 |
| Rest of the two full runs | 101 | 0 |
| Stability second pass | 20 | 0 |
| Total | 164 | 0 |

## Numbers

Kappa is agreement after removing agreement by chance (1 perfect, 0 chance). The range shows the uncertainty with only 40 answers.

| Question to the judge | Kappa | 95 % range | Same answer as Claude |
|---|---|---|---|
| Faithful (supported by the evidence) | +0.61 | +0.29 to +0.84 | 82 % |
| Citations correct | +0.76 | +0.52 to +0.95 | 90 % |
| Relevant | +0.41 | +0.18 to +0.66 | 72 % |
| Says "not covered" | +0.93 | +0.73 to +1.00 | 98 % |
| Answer passes (main score) | +0.73 | +0.38 to +1.00 | 92 % |

- The stop line is met on the value, not on the whole range: the low end (0.29) is under 0.40.
- "Relevant" is weakest. The judge says yes more often than Claude.
- Details: `data/eval/reports/gen-agreement.md`, with every disagreement listed.

Asked twice about the same 20 answers, the judge sometimes changes its mind, so a small gap between two models can be judge noise.

| Question | Same verdict both times |
|---|---|
| Faithful | 17 of 20 |
| Citations correct | 18 of 20 |
| Relevant | 18 of 20 |
| Says "not covered" | 20 of 20 |
| All four together | 15 of 20 |

- Details: second prompt on the small model, seed 0; `data/eval/reports/gen-stability.md`.

Three of 273 texts the judge wrote repeated 80 or more characters of the evidence word for word. One was removed.

| Run (prompt and model) | Question | Field | Shared characters | Also in the committed answer | Action |
|---|---|---|---|---|---|
| first prompt, small model | q045 | unsupported claim | 97 | all | kept |
| second prompt, larger model | q018 | reason | 94 | no | replaced by a "removed" note |
| second prompt, larger model | q003 | unsupported claim | 86 | 85 of 86 | kept |

- Details: longest common substring against the full chunk text of that answer's evidence, held in memory only. 8 texts shared 60 or more characters, 20 shared 40 or more (counted before the removal). Verdicts and hashes are unchanged by the removal.

## Checks run

All checks pass.

- Details: `pytest tests/` 1092 passed; `ruff check .` clean; `ruff format --check app scripts tests` clean; `mypy app/` no issues; `bandit -r app/ -c pyproject.toml` exit 0. These were run by the main session after the task, because tests were on hold while the other task was timing a model. The agreement command was run again after a wording fix in the report header.

## Differences from the plan

No change in method.

- Details: 164 calls instead of the earlier estimate of about 280, because the first prompt's run is judged only for its 14 rated answers. The optional second judge model was left out at the re-plan.

## Needs the owner

Nothing to decide now. Two judge texts still repeat evidence that is also in the committed answers (table above); the answers themselves are stored by design.

## Files changed

- `app/evaluation/judge.py`, `app/evaluation/gen_report.py`, `tests/test_eval_judge.py`
- `data/eval/judgements/` (three files)
- `data/eval/reports/gen-judge-trial.md`, `gen-agreement.md`, `gen-stability.md`
