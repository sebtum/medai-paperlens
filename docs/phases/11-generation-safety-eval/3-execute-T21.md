# Phase 11, the new model's full answer run (T21): report

## Result

Done on 2026-11-28. The new small answer model (OCC-RAG, 0.6 billion parameters) answered all 65 test questions in one run of about 43 minutes, without a restart.

- Details: run file `data/eval/gen_runs/occ_occ-rag-0.6b.json`, code version `363c71b`, 1 session. The first try on 2026-11-27 stopped for low memory after 15 of 65 answers and left no result file.

## What was built or measured

Two changes made the run possible: the generate command now saves every answer at once, and the model server no longer keeps old prompts in memory.

- Details, saving: unfinished answers go to `<run name>.partial.json` (not committed). Running the same command again generates only the missing questions. A resume with other settings is refused and names them. `--force` starts over. Reading a partial file as a finished run is refused.
- Details, memory: the model server's prompt cache (saved copies of earlier prompts) is off through the Windows user variable `LLAMA_ARG_CACHE_RAM=0`. Delete the variable to undo it.

## Numbers

The model declined often: 15 of the 45 questions the papers can answer got "not covered", and 4 more answers were cut off. No number here says whether an answer is true; the judge does that next. The question set is LLM-made, not human-verified.

| Status the model gave | Papers can answer (45) | Papers cannot answer (20) | All |
|---|---|---|---|
| answered | 26 | 2 | 28 |
| not covered | 15 | 18 | 33 |
| cut off before an answer | 4 | 0 | 4 |

| Measure | Value |
|---|---|
| Citation rule: markers ok / not covered / no markers | 25 / 33 / 7 |
| References per answer with text (mean) | 1.68 |
| Answers with text and no reference | 3 of 28 |
| Total answer time, median / 90th percentile / longest | 31.6 / 63.1 / 117.6 seconds |
| Time to first token, median / 90th percentile | 7.4 / 10.3 seconds |
| Free memory before / after | 4.45 / 4.4 GB |

- Details: full tables are in `data/eval/reports/gen-run-occ_occ-rag-0.6b.md`. Answer times did not rise toward the end, so memory growth did not slow the run. They are higher than the three-question check (18 to 24 seconds) and close to the earlier 39-question run of the same model on real search results (36.4 seconds median; its other 39-question run, on hand-picked evidence, took 25.8).
- Details, repetition: one output (question q050, which the papers cannot answer) wrote the status word 146 times. The first and last word agree, so its result is the same either way. It matters for the live stream in the app, which reacts to the first word.
- Details, copied text: 2 answers (q018, q024) repeat 80 characters or more from their evidence word for word (longest 129). For comparison, three older committed runs: current small model 3 answers (longest 211), larger model 8 (longest 130), the small model with the first prompt 15 (longest 487). The two answers stay in the run file.

## Checks run

All code checks pass, the live checks of the memory setting and of resuming passed, and the result file passed all 15 checks. One expected contract check fails.

| Check | Result |
|---|---|
| `pytest tests/` | 1118 passed |
| `ruff check .`, `ruff format --check app scripts tests` | clean |
| `mypy app/` | no issues, 52 files |
| `bandit -r app/ -c pyproject.toml` | exit 0 |
| Memory check: 3 real questions | exit 0; server log says the prompt cache is disabled |
| Resume check: process killed after answer 2, same command again | only question 3 generated; 3 answers; no partial file left |
| Run file checks | 15 of 15 pass |
| Static contract check | fails: `tests/test_stream_contract.py` does not exist yet |

- Details, run file checks: 65 answers with unique ids; each has a status; no `<|source_start|>`, no uppercase status word, no reasoning, no text of chunk 0 of paper `maira_2`; markers match the stored references. The run report shares at most 20 characters in a row with any evidence text.
- Details, contract: the test file is created in the third milestone. Nothing was changed to silence it.

## Differences from the plan

Existing tests were changed, one file outside this task's list was edited, and a few steps were done differently.

- Four older tests in `tests/test_eval_generation.py` were changed. They expected a failed run to leave no file at all; the plan now says saved answers are kept. They are `test_empty_answer_fails_the_run_with_the_question_id`, `test_generation_error_fails_the_run_and_leaves_no_file` (now `..._no_finished_file`), `test_interrupted_run_leaves_no_file` (now `..._no_finished_file`) and `test_a_failed_occ_run_writes_no_reasoning` (now `test_a_failed_occ_run_keeps_the_reasoning_of_the_saved_answers_only`).
- The help text of `--force` was updated in `scripts/eval_generation.py`. The task does not own that file, so the ownership check of this wave reports it. No behaviour changed in that file.
- Claude restarted the model server (owner approved); the plan expected the owner to do it.
- The resume check ended the process by force instead of with Ctrl+C.
- A resume also compares the version of the reference rule, and one more temporary file name is ignored by git.
- The code was committed before the full run, so the run records a clean code version.
- The session's end-of-reply check ran a test command of about 14 seconds as the run started. The first one or two answer times may be too slow.

## Needs the owner

Nothing for this task.

## Files changed

- Committed in `363c71b`: `app/evaluation/generation.py`, `scripts/eval_generation.py`, `tests/test_eval_generation.py`, `.gitignore`
- New: `data/eval/gen_runs/occ_occ-rag-0.6b.json`, `data/eval/reports/gen-run-occ_occ-rag-0.6b.md`, this report
