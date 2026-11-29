# Phase 11, T6: Judge, scoring and comparison code

## Result

Done. The Gemini judge, the "answer passes" score, Cohen's kappa and the paired comparison for answer runs are built and tested with fakes. One real Gemini call confirmed that Gemini accepts the verdict schema as written.

## What was built or measured

New commands in `scripts/eval_generation.py`: `judge`, `compare`, `agreement`, `stability`. The existing `generate` still works and its tests are green. Everything here rests on an LLM judge and an LLM-labelled golden set; there is no human rater, and every report header says so.

### The judge and its files

The judge reads one answer at a time and gives four yes/no answers, a list of unsupported claims and a short reason. Results go to `data/eval/judgements/<run>__<judge>.jsonl`.

- Details: `app/evaluation/judge.py`.
  - The rubric is one constant, `JUDGE_RUBRIC`, which sits word for word at the start of `JUDGE_PROMPT_TEMPLATE`. `render_judge_prompt(question, evidence, answer)` builds the full prompt. Claude's blind ratings in the calibration task should use `JUDGE_RUBRIC` as written.
  - Schema `JudgeVerdict`: `faithful`, `citations_correct`, `relevant`, `says_not_covered`, `unsupported_claims` (at most 3, each at most 300 characters), `reason` (at most 500 characters). All fields are required. A reply that overruns the lengths a little is cut to size before it is checked, so a cosmetic overrun does not cost a call.
  - Evidence is rebuilt exactly as the generator saw it: chunk payloads from Qdrant by `(paper_id, chunk_index)` (the refs stored in the run file), formatted by the same `build_generation_prompt` and the runner's own citation builder. It stays in memory. A test checks the judge prompt against a literal expected evidence block, and that no chunk text is in any file written.
  - File layout: first line `{"meta": ...}` (run, judge model, temperature, schema version, prompt hash, config hash, the no-human-rater note); then one line per answer: `id`, `answer_sha256`, `config_sha256`, `verdict` (or `null`), `error`. The config hash covers the prompt text, the model, the temperature, the schema version and the schema itself.
  - Resume: an answer with a verdict that matches both the answer hash and the config hash is skipped. The file is rewritten through a temporary file after every verdict, so a stop loses nothing.
  - Spacing: 4 seconds between calls (15 a minute). It is a field of `JudgeServices` (`spacing_s`, `sleep`, `clock`), so tests use a fake clock. CLI option `--spacing-seconds`.
  - A malformed verdict (`StructuredOutputError`) is retried once, then stored as `judge_error: ...` with no verdict. A repeated `judge` command tries those answers again.
  - A rate-limit error (code 429, `RESOURCE_EXHAUSTED`) or any other call error stops the pass: finished verdicts are saved, the command raises `JudgePassStoppedError` with a "run the same command again to resume" message, exit code 1.
  - The judge refuses a run made on another golden file than the current `golden.jsonl`.

### The score and the comparison

"Answer passes" is as in the plan. `compare A B` prints and optionally writes (`--out`) a report with the decision rule and all the rates.

- Details:
  - On-corpus passes: faithful, citations correct, relevant, and `says_not_covered` is false. Off-corpus passes: `says_not_covered` and faithful (the plan's wording "claims nothing the evidence does not support"; `citations_correct` and `relevant` do not matter there).
  - `compare_gen_runs` refuses runs with a missing verdict, a `judge_error`, a verdict made with another judge config, a verdict for an older answer, or runs with different question sets. The messages name the question ids and tell you to run `judge` again.
  - `paired_score_comparison(scores_a, scores_b, types)` was extracted from `compare_runs` in `app/evaluation/compare.py` (new result type `PairedScores`). `compare_runs` now calls it. `verdict()` accepts either result type. The generation comparison uses all questions (off-corpus included) and the same stratified bootstrap (1000 resamples, seed 0).
  - Rates in the report: pass rate (all, on-corpus, off-corpus); faithful, citations correct and relevant (on-corpus), faithful (off-corpus); correct "not covered" rate (off-corpus); false "not covered" rate (on-corpus); citation-rule pass rate (status `ok` or `not_covered`; all, on, off); answer time and time to first token (median and 90th percentile). `app/evaluation/gen_report.py` has the renderers.

### Kappa, agreement and stability

- Details: `app/evaluation/agreement.py`. `cohen_kappa(a, b)` gives kappa, raw agreement and a bootstrap 95 % range (1000 resamples, seed 0, numpy). If either rater is constant over all items, kappa is reported as undefined with a reason, not 0. A resample in which a rater is constant has no kappa and is skipped; if fewer than half the resamples are usable, no range is given.
  - `agreement --ratings R --judgements J...`: kappa per criterion for the four criteria plus a derived row `answer_passes`. Ratings file: one JSON object per line with `run`, `id`, and the four criteria as true/false (joined to the judgement files by `(run, id)`; a `meta` line is skipped; every rated answer needs a judge verdict). The question type for `answer_passes` comes from the golden set.
  - `stability --run N --sample 20 [--seed 0]`: picks a seeded sample (sorted ids), judges them again, and reports the share of identical verdicts per criterion and for all four together. It does not change the stored judgement file. It needs a finished judge pass of the same judge.

## Numbers

One real call, not part of the test suite.

| Item | Value |
|---|---|
| Model | `gemini-3.5-flash-lite`, temperature 0 |
| Date | 2026-11-22 |
| Input | invented text: a made-up planet "Zorb", one evidence line, a two-sentence answer; not a golden question, not a stored answer |
| Schema | the real `JudgeVerdict` (list with `maxItems` 3, string `maxLength`, all fields required) |
| Result | accepted, parsed with no error |

The reply was sensible: `faithful` false, `citations_correct` false, `relevant` true, `says_not_covered` false, one unsupported claim ("Zorb has two moons"), and a one-sentence reason. So the schema needed no change. The key came from `.env` and was never printed. The probe script was in the scratchpad, not in the repo.

## Checks run

| Command | Outcome |
|---|---|
| `./.venv/Scripts/pytest.exe tests/test_eval_judge.py tests/test_eval_agreement.py tests/test_eval_compare.py tests/test_eval_generation.py -q` | 150 passed |
| `./.venv/Scripts/ruff.exe check` on my files, `app/evaluation`, `scripts/eval_generation.py`, the three test files | passed; formatted |
| `./.venv/Scripts/mypy.exe app/` | one error, not in my files: `app/evaluation/safety_eval.py:1467` (the safety task's work in progress, `TuneResult | None`). My files are clean. |

- Details: the retrieval tests in `tests/test_eval_compare.py` pass unchanged; I added three tests for the new function (it gives the same numbers as `compare_runs`; it works with pass scores over all questions including off-corpus; it refuses mismatched input). `tests/test_eval_judge.py` covers: rubric content, prompt content, schema limits and the cut-to-size rule, config hash, rate-limit detection, evidence identical to a literal expected block, no chunk text on disk, resume (nothing re-judged; only a changed answer re-judged; another judge model gets its own file), rate-limit stop and resume, another call error stop, one retry on a malformed verdict, `judge_error` after two, spacing on a fake clock, golden hash mismatch, missing chunk, the pass rule (a truth table), scoring refusals (missing, failed, stale answer, other config, no file), rates, comparison (adopt, no change, one type clearly worse, different questions, unjudged run), report caveats and ASCII only, ratings errors, agreement (including an undefined kappa), stability (sample, identical share, stored file untouched, rate-limit stop), and the CLI (exit codes, report file, `generate` still present). Whole suite, bandit and pip-audit were not run (brief rule). I waited for the timing lock to be gone (it was held by the other agents for a long time) before running pytest, mypy and the real call.

## Differences from the plan

- "Prompt hash" is a config hash: it covers the prompt, the model, the temperature, the schema version and the schema. Resume uses this hash plus the answer hash.
- The judgement file stores `judge_error` as an `error` string on a line with `verdict: null`, and the next `judge` run tries those again.
- `says_not_covered` is judged on its own, `relevant` is false for an answer that only says "not covered" (rubric wording, to make Claude's blind ratings consistent with the judge).
- I ran `ruff format app` once by mistake, which could have reformatted files of the safety task (whitespace only). Git shows those files as changed anyway; I did not edit them.
- Otherwise none.

## Needs the owner

- Nothing blocks the next task. For the calibration task: use `JUDGE_RUBRIC` word for word and write the ratings file in the layout above (`run`, `id`, `faithful`, `citations_correct`, `relevant`, `says_not_covered`, one object per line).
- The `.env` line `GEMINI_MODEL=gemini-2.5-flash-lite` (T1 report) does not affect the judge, which gets its model name from `--judge-model` (default `gemini-3.5-flash-lite`).
- The judge is limited to 500 calls a day on the free tier, and each retry of a malformed verdict is one call.

## Files changed

- `app/evaluation/judge.py` (new)
- `app/evaluation/agreement.py` (new)
- `app/evaluation/gen_report.py` (new)
- `app/evaluation/compare.py` (`paired_score_comparison`, `PairedScores`; `compare_runs` and `verdict` use them)
- `scripts/eval_generation.py` (subcommands `judge`, `compare`, `agreement`, `stability`; `main` takes an optional `judge_services`)
- `tests/test_eval_judge.py` (new)
- `tests/test_eval_agreement.py` (new)
- `tests/test_eval_compare.py` (three tests added)
- `docs/phases/11-generation-safety-eval/3-execute-T6.md` (this report)
