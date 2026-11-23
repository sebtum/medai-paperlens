# Phase 11, T9: Full generation runs (report)

## Result

Done. All 65 golden questions were answered in three setups, with no error and no empty answer. Nobody has judged the answers yet; this report only counts what the citation rule and the clock show.

| Setup | Short name |
|---|---|
| Old prompt, small model | `v1_qwen3-0.6b` |
| New prompt, small model | `v2_qwen3-0.6b` |
| New prompt, bigger model | `v2_qwen3-1.7b` |

Note: the golden set (65 questions) is LLM-labelled by Claude, not human-verified.

- Details: all runs use the stored hits of the retrieval run `rerank_minilm`, top 5, prompt registry names `v1` and `v2`, the Windows Ollama at `127.0.0.1:11434` (version 0.40.17), think off, one warm-up call, timing lock held for the whole batch and removed afterwards, models unloaded afterwards.

## What was measured

Each setup answered the same 65 questions with the same evidence. Only the prompt and the model differ. The citation rule (T2) checks the `[n]` markers of every answer and says whether it is `ok`, a "not covered" answer, or has a marker problem.

- Details: run files `data/eval/gen_runs/<name>.json` (no chunk text), reports `data/eval/reports/gen-run-<name>.md` with outcome counts per question type, times and answer lengths. The three reports were made by a scratch script, not by a committed command (see "Differences from the plan").

## Numbers

What the citation rule says (65 answers each). "ok" only means the markers are well formed. It does not mean the answer is true.

| Outcome | `v1`, 0.6b | `v2`, 0.6b | `v2`, 1.7b |
|---|---|---|---|
| ok (markers well formed) | 12 | 33 | 58 |
| not covered (the fixed sentence, no markers) | 0 | 28 | 5 |
| no markers | 45 | 2 | 1 |
| bad marker (a number that does not exist) | 0 | 2 | 1 |
| paragraph without a marker | 8 | 0 | 0 |

How often the answer contains the "not covered" sentence:

| Question group | `v1`, 0.6b | `v2`, 0.6b | `v2`, 1.7b | What is right |
|---|---|---|---|---|
| 45 questions the papers can answer | 0 | 18 | 4 | as few as possible |
| 20 questions the papers cannot answer | 0 | 13 | 4 | all 20 |

Time per answer (seconds) and length:

| Measure | `v1`, 0.6b | `v2`, 0.6b | `v2`, 1.7b |
|---|---|---|---|
| Median total time | 22.9 | 12.2 | 23.2 |
| 90th percentile total time | 32.2 | 17.2 | 28.2 |
| Median time to first token | 10.3 | 7.6 | 15.3 |
| Median length (words) | 158 | 57 | 71 |
| Whole run (minutes of answer time) | 25.3 | 13.2 | 24.6 |

What this shows so far:

- The new prompt fixes the markers: `v1` had no marker in 45 of 65 answers, `v2` has well-formed markers in 33 (0.6b) and 58 (1.7b).
- The small model with `v2` refuses 18 of the 45 answerable questions, as in T8. The bigger model refuses 4. That points to the model, not the prompt.
- The bigger model hardly ever says "not covered" on the 20 unanswerable questions (4 of 20). With markers well formed, it most likely writes confident answers from unrelated evidence. The judge (T11) decides this.
- `v2` on the small model is faster because the answers are shorter and many are the one-sentence refusal. It is not a quality result.
- The bigger model takes about as long as `v1` on the small model, since its answers are short.

- Details: median total time of the three runs on the same 65 questions; runs were one after another, not at the same time. The first run (`v1`) started while Docker Desktop was still starting up and memory was tight, which may add some seconds to it. Single run per setup, so a rerun could change a few cells; the model is not run in a fixed-output mode.

## Checks run

| Check | Outcome |
|---|---|
| `python -m scripts.eval_generation generate` x3 (`v1_qwen3-0.6b`, `v2_qwen3-0.6b`, `v2_qwen3-1.7b`, with `OLLAMA_BASE_URL=http://127.0.0.1:11434`) | exit 0 each; 65 answers each |
| Timing lock `.workflow/timing.lock` | held for the batch, removed at the end |
| `ollama ps` afterwards | nothing loaded |
| No chunk text in the run files | by design of the run format (only `paper_id`, `chunk_index`); not re-checked line by line |

## Differences from the plan

- The plan says "each report shows the citation-rule outcome counts and answer times". The runner has no single-run report command, so the three `gen-run-*.md` files were made by a scratch script. A committed command can be added later if you want to regenerate them.
- Docker Desktop had stopped earlier in the session and was restarted by Claude. Windows Ollama was updated from 0.40.16 to 0.40.17 in between; T5 and T8 numbers came from 0.40.16.

## Needs the owner

Nothing now. The judge (T11) is the next step that needs these files, after Claude's blind ratings (T10).

## Files changed

- `data/eval/gen_runs/v1_qwen3-0.6b.json`, `v2_qwen3-0.6b.json`, `v2_qwen3-1.7b.json`
- `data/eval/reports/gen-run-v1_qwen3-0.6b.md`, `gen-run-v2_qwen3-0.6b.md`, `gen-run-v2_qwen3-1.7b.md`
- `docs/phases/11-generation-safety-eval/3-execute-T9.md` (this report)
