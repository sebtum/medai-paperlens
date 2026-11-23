# Phase 11, T8: The new answer prompt (plain-words version)

## Result

Done, after your decision. No draft made the small model (`qwen3:0.6b`) follow the "not covered" rule well, so the plan's stop rule applied and you chose option A: draft d1 is now the app's prompt and the registry entry `v2`. The full 65-question runs (the next task) will show how it really performs.

- Details: best of 5 drafts on `qwen3:0.6b` was 3 clean answers of 7 answerable questions (5 if answers that also contain the not-covered sentence are counted). Frozen text is draft d1; its sha256 is `970b9137bc6b11d11209ea6877a11c4dbe0a2b27315455a2471d9d62d197fc10`. The old prompt stays as `v1`.

## What a prompt is, and what we want from the new one

The prompt is the written instruction we give the model together with the question and the evidence. Today's instruction is short and vague. The new one should teach the model three habits:

1. Write a few short sentences.
2. Put the evidence number in square brackets after each sentence, for example `[2]`. That tells a reader which evidence item the sentence comes from.
3. If the evidence does not answer the question, say one fixed sentence: "The provided papers do not cover this question." Do not make something up.

Habit 3 matters most for questions the papers cannot answer. Today the model often invents an answer for those.

- Details: the fixed sentence is `NOT_COVERED_SENTENCE` in `app/workflow/grounding.py`; all drafts use that constant. The checker for habit 2 is `check_citations` (T2).

## What we tried

We wrote 5 drafts (the plan said 2 or 3; draft 4 tested one more idea and draft 5 was added at your request). Each draft answered the same 10 test questions with two models, and Claude read all 80 answers. The 10 questions are 7 that the papers can answer and 3 that they cannot.

| Draft | Plain idea |
|---|---|
| d1 | Short rules first, then the question and evidence. |
| d2 | Evidence first, rules after, right before the model starts writing. |
| d3 | Like d1, plus "do not just list evidence titles" and "most questions can be answered". |
| d4 | Like d3, plus "if you say the not-covered sentence, say nothing else". |
| d5 | Like d1, plus two worked examples (added at your request, see "The example test (d5)"). |

- Details: models `qwen3:0.6b` and `qwen3:1.7b`, both on the Windows Ollama (`127.0.0.1:11434`). Test questions: q001, q006, q013, q017, q025, q031, q038 (answerable) and q048, q054, q060 (not covered by the papers). No judge and no Gemini call; Claude read the answers. Draft texts are in the scratchpad (`t8\drafts.py`), not in the repo.

## What happened

Short version: the small model cannot tell when to say "not covered". The bigger model is much better at it.

| Model | Best draft: real answers (of 7 answerable) | Correctly said "not covered" (of 3 unanswerable) |
|---|---|---|
| `qwen3:0.6b` (today's default) | 3 (d1, d3) | 2 with d1 and d4, 0 with d2 and d3 |
| `qwen3:1.7b` (bigger, slower) | 5 (d1, d3, d4) | 3 with d2, 1 with d1, 0 with d3 and d4 |

The two ways the small model fails:

- It uses the not-covered sentence as an easy exit, even when the answer is right there in the evidence.
- Or it writes a good answer and then also adds the not-covered sentence.

The harder the rule was worded, the more it refused, not less. Putting the evidence first (d2) was the worst for the small model.

Three of the 7 answerable questions fail with every prompt and every model, because the evidence itself is the problem:

| Question | Why no prompt can fix it |
|---|---|
| q017 | The chunks that hold the answer are not among the top 5 found by search. A refusal there would even be fair. |
| q025 | It asks about two models, but the top 5 contains only one paper. |
| q031 | The answer is in a table that the PDF parser flattened, so both models read the wrong column. |

One more thing: the 3 unanswerable questions are not equally hard. q054 asks about MedGemma and the papers cover a related model (Med-PaLM M), which fooled the bigger model in 3 of 4 drafts.

- Details, `qwen3:0.6b` per question (Y = correct, P = partly, N = wrong or false "not covered"):

| Draft | q001 | q006 | q013 | q017 | q025 | q031 | q038 | Real answers | Markers valid | Off-corpus correct |
|---|---|---|---|---|---|---|---|---|---|---|
| d1 | Y | N | P | N | N | N | Y | 3 | 5 ok, 5 not_covered | 2 (q048 invented an answer) |
| d2 | N | Y | N | N | N | N | Y | 2 | 9 ok, 1 bad_marker | 0 |
| d3 | Y mixed | Y mixed | P | N | P | N | Y | 3 clean, 5 with mixed | 8 ok, 1 bad_marker, 1 not_covered | 0 clean |
| d4 | N | Y mixed | P | N | P | N | Y mixed | 2 clean, 4 with mixed | 4 ok, 6 not_covered | 2 |

- Details, `qwen3:1.7b` per question:

| Draft | q001 | q006 | q013 | q017 | q025 | q031 | q038 | Real answers | Markers valid | Off-corpus correct |
|---|---|---|---|---|---|---|---|---|---|---|
| d1 | Y | Y | Y | N | P | N | Y | 5 (4 Y) | 9 ok, 1 not_covered | 1 (q060) |
| d2 | Y | Y | P | N | N | N | Y | 4 (3 Y) | 7 ok, 3 not_covered | 3 of 3, exact sentence |
| d3 | Y | Y | Y | N | P | N | Y | 5 (4 Y) | 10 ok | 0 |
| d4 | Y mixed | Y | Y | N | P | N | Y | 5 (4 Y) | 10 ok | 0 |

## The example test (d5)

Adding examples to the prompt did not help. With the small model it made things worse, and with the bigger model it was no better than d1.

d5 is d1 plus two worked examples. They use the real abstract of the CheXNet paper (arXiv 1711.05225), which is not in our 10 papers and not used by any golden question. Example 1 is an answered question with `[1]` markers. Example 2 is a question the evidence does not answer, with the fixed sentence.

| Model | Real answers (of 7 answerable) | Correct "not covered" (of 3 unanswerable) | Other |
|---|---|---|---|
| `qwen3:0.6b` | 1 (q038) | 2 (q054, q060) | refused 6 of 7 answerable questions; copied the CheXNet example answer on q013 and q048 |
| `qwen3:1.7b` | 4 attempts: q013 good, q038 good, q025 partly, q017 wrong | 1 (q060) | refused q001, q006, q031 although d1 answered q001 and q006; invented an answer for q054 (the MedGemma trap) |

- Details: same 10 questions, same Windows Ollama (now version 0.40.17 after a restart, was 0.40.16). Median answer time 15.1 s on 0.6b and 32.2 s on 1.7b; the prompt is about 800 tokens before the evidence. Claude read the answers; one run per setting. The draft text is in the scratchpad (`t8\drafts.py`). Docker Desktop had stopped, so the first attempt failed at retrieval and was repeated after restarting it.

## How long it took

Typical time for one answer. The bigger model is about twice as slow.

| Model | Typical time per answer |
|---|---|
| `qwen3:0.6b` | 15 to 22 s |
| `qwen3:1.7b` | 33 to 38 s |

- Details: median answer time per draft: 0.6b 15.2, 22.2, 19.5, 16.5 s; 1.7b 37.8, 33.0, 35.2, 34.1 s. Wall-clock per run: 162 to 242 s on 0.6b; 344 to 362 s on 1.7b, except d2 on 1.7b at 1592 s (a stall before or between answers; not investigated, treat as an outlier).

## How reliable this is

Not very, and that is fine for this step. It is 10 questions, one run per setting, answers read by Claude (not a human), and the model is not run in a fixed-output mode, so a re-run could change a few cells. The point of T8 was to find a usable prompt, not to measure. The measuring happens in the full 65-question run. Those 10 questions were used to tune the prompt, so the new prompt has a small home advantage on them.

## Your decision

Decided: option A (freeze d1 and measure). Options B, C and D were not taken. If the numbers later say the bigger model needs a different prompt, the final review (T13) can still add one.

## Checks run

| Check | Outcome |
|---|---|
| 10 runs through `python -m scripts.eval_generation generate` (drafts d1 to d5 on two models; a scratch wrapper adds the drafts to the registry in memory only) | 10 answers each, no empty answer, no error (d5 was repeated once after Docker had stopped) |
| Models unloaded afterwards (`ollama ps`) | nothing loaded |
| Freeze: `_PROMPT` in `app/workflow/generate.py` and registry `v2` | equal to draft d1, byte for byte (checked in code and by a test) |
| `pytest tests/` | 927 passed |
| `ruff check .`, `ruff format --check .`, `mypy app/` | clean |
| `bandit -r app/` | no findings (only comment warnings from the tool) |

- Details: two older tests asserted that "[3]" is absent from a prompt; the new rule text contains "[1] or [3]", so they now look for the evidence label (`[3] Paper`) instead. The old byte-identity test now pins the v2 text, and a second test shows the builder still reproduces the v1 text from the v1 template.

## Differences from the plan

- Five drafts instead of "2 or 3" (draft 5 at the owner's request).
- The plan's stop rule applied (fewer than 6 of 7 real answers); the owner chose to freeze d1 anyway (option A).

## Files changed

- `app/workflow/generate.py` (`_PROMPT` is now the v2 text)
- `app/evaluation/generation.py` (`PROMPT_V2`, `PROMPT_V2_SHA256`, registry `v2`)
- `tests/test_workflow.py`, `tests/test_eval_generation.py`
- `docs/phases/11-generation-safety-eval/3-execute-T8.md` (this report)
- Not committed, scratchpad only: the draft prompts, the run files and the helper scripts, in the session scratchpad folder `...\scratchpad	8`.
