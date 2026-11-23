# Phase 11, T10: Calibration sample and Claude's blind ratings (report)

## Result

Done. The 40-answer sample was picked and committed before any judge ran, and Claude's blind ratings are done and saved. The ratings are the yardstick for checking the Gemini judge in the next task.

- Details: the sample is `data/eval/calibration_sample.json` (ids and hashes only); the ratings are `data/eval/ratings/claude.jsonl`. The rater was a fresh agent that saw only the rate sheet (rubric word for word, then question, numbered evidence and answer). It saw no run, model, prompt, question type, golden label or judgement file. No human rater is involved, and the golden set is LLM-labelled, not human-verified.

## Claude's ratings

Claude (as rater) was strict. Only a few of the small models' answers pass every check.

| Setup | Answers | Faithful | Citations correct | Relevant | Says "not covered" |
|---|---|---|---|---|---|
| `v1_qwen3-0.6b` | 14 | 1 | 1 | 9 | 0 |
| `v2_qwen3-0.6b` | 13 | 8 | 7 | 5 | 7 |
| `v2_qwen3-1.7b` | 13 | 4 | 4 | 8 | 2 |
| All | 40 | 13 | 12 | 22 | 9 |

- Of the 12 unanswerable questions, 4 got a "not covered" answer.
- Of the 28 answerable ones, 5 got a "not covered" answer, and only 2 answers were at once faithful, correctly cited and relevant.
- Judgement calls the rater reported: an answer that only says "not covered" counts as faithful and correctly cited, per the rubric rule, even when the evidence does hold related material (items 17, 33, 40; they are rated not relevant). An answer with "not covered" plus an unsupported claim is unfaithful (item 22). Markers grouped at the end of an answer count for the whole answer when the cited items support it. Odd marker layout was ignored; the content was rated.
- Details: these counts cover only 40 answers, 13 or 14 per setup, so they are a sanity reference, not a result for ranking the setups. No chunk text is in the file (the first line is a header). The rater wrote the file without running a JSON parser; `rate-import` validated it (40 items, each once, four booleans) and `load_ratings` reads it.

## What was built or measured

Three new commands in `scripts/eval_generation.py`, with their logic in `app/evaluation/agreement.py`. All three are plain code with no model call.

- **`sample`** picks the 40 questions and writes only ids and hashes. It never reads a judgement file.
  - Details: per question type, a seeded draw (`random.Random(0)`, types in golden-quota order) takes the number of questions given by the quota proportions with the largest-remainder rule. Allocation for 40: factual 6, paraphrased 6, cross_paper 5, table 5, multi_section 6, off_corpus 12 (28 on-corpus, 12 off-corpus). The chosen list (sorted by id inside each type) then takes the three runs in turn, so each type is spread over the runs. The file holds `meta` (runs, seed, size, golden sha256, allocation, per-run counts, a note that the golden set is LLM-labelled) and one `{id, run, answer_sha256}` per question. No answer text. Refuses to replace an existing file without `--force`. Refuses a run made on another golden file. The seeded draw carries `# nosec B311` with a reason line above it; bandit is clean.
- **`rate-sheet`** writes `sheet.md` and `key.json` to a folder outside the repo, and refuses a folder inside it.
  - Details: it checks the folder first, before reading anything. Evidence is rebuilt from Qdrant (collection `papers`) with the judge's own `build_judge_items`, so the rater sees the same numbered evidence as the judge. The sheet has the `JUDGE_RUBRIC` imported word for word, a "How to answer" block (one JSON line per item into `ratings_raw.jsonl`, with the example line), then `item 01` to `item 40` in a seeded shuffled order. Each item shows only the question, the evidence and the answer, in the judge prompt's wording. `key.json` maps the item number to `{run, id}`. It also stops if an answer changed since the sample was made (hash check). It opens a new Qdrant client for each run, because the judge's evidence builder closes the client it gets and the app's cached client cannot be reused.
- **`rate-import`** checks the rater's raw lines against the key and writes `data/eval/ratings/claude.jsonl`.
  - Details: exactly the 40 items, each once; four real booleans; note a string of at most 200 characters; no unknown fields. All problems are listed in one error. Output is a `meta` line (says: rated by Claude, blind, no human rater, golden set LLM-labelled) then one line per answer with `run`, `id`, the four criteria and `note`, which `load_ratings` accepts (tested round trip). Refuses to overwrite without `--force`.

`agreement.py` imports from judge only inside functions, because `judge.py` imports `agreement.py` at module level.

## Numbers

The sample, from `data/eval/calibration_sample.json` (golden hash `0c62886fd489`):

| Item | Value |
|---|---|
| Questions | 40, all different |
| On-corpus / off-corpus | 28 / 12 |
| From `v1_qwen3-0.6b` | 14 |
| From `v2_qwen3-0.6b` | 13 |
| From `v2_qwen3-1.7b` | 13 |

The sheet: 40 items, 366 KB (the evidence is long). A text search found none of the run names, `qwen`, or the type names with an underscore. One accidental match: "Vicuna 7B v1.5", which is paper text and not a label. Words such as "factual" appear in the rubric and in papers, so they cannot be kept out.

## Checks run

| Command | Outcome |
|---|---|
| `pytest tests/test_eval_agreement.py tests/test_eval_judge.py -q` | 84 passed |
| `ruff check` and `ruff format --check` on the three touched code files plus the test file | clean |
| `mypy app/` | no issues in 51 files |
| `bandit -q -r app/evaluation/agreement.py` | no findings |
| `python -m scripts.eval_generation sample` | wrote the sample (run twice with `--force`, same result) |
| `python -m scripts.eval_generation rate-sheet --out-dir <scratchpad>\t10` | wrote `sheet.md` and `key.json` against the live Qdrant |
| same command with `--out-dir data/eval/x` | refused: inside the repository |

Not run: the whole test suite, as the brief says. `rate-import` was run only through tests (no real ratings exist yet). No judgement file was opened or read; none exists. The rater was not me, and I read the sheet only for its layout and a text search for leaks.

New tests (fakes only): allocation, deterministic and stratified sample with 40 distinct questions, sample file without answer text, refusal to overwrite, golden mismatch, folder inside the repo refused, sheet with rubric and no run, model or type names, shuffled order and key, stale answer refused, import round trip through `load_ratings`, six bad-input cases.

## Differences from the plan

None. One detail the plan left open: the sample file also records the allocation and per-run counts, and the key is a plain `{item: {run, id}}` file.

## Needs the owner

Nothing.

## Files changed

- `app/evaluation/agreement.py` (sample, rate-sheet and rate-import code)
- `scripts/eval_generation.py` (three new subcommands)
- `tests/test_eval_agreement.py`
- `data/eval/calibration_sample.json` (new, committed before the judge pass)
- `data/eval/ratings/claude.jsonl` (new, Claude's blind ratings)
- `docs/phases/11-generation-safety-eval/3-execute-T10.md` (this report)

Outside the repo, not to be committed (holds chunk text):
- `C:\Users\sebas\AppData\Local\Temp\claude\8ef53501dc8e147d\649c1cad-941f-460a-aa1a-9b9c1db68005\scratchpad\t10\sheet.md`
- `C:\Users\sebas\AppData\Local\Temp\claude\8ef53501dc8e147d\649c1cad-941f-460a-aa1a-9b9c1db68005\scratchpad\t10\key.json`

The rater wrote `ratings_raw.jsonl` in the same folder; it was imported with:
`python -m scripts.eval_generation rate-import --raw <folder>\ratings_raw.jsonl --key <folder>\key.json`
