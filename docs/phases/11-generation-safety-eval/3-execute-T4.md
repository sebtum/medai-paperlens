# Phase 11, T4: Generation runner

## Result

Done. A new command, `eval_generation generate`, makes a generator answer the golden questions on fixed, stored retrieval and writes the answers and their times to a run file. Tests pass, and one real smoke run on 2 questions with `qwen3:0.6b` worked.

## What was built or measured

The runner takes the stored top 5 hits of the Phase 10 run `rerank_minilm`, builds the same prompt the app builds, asks the generator, and records the answer, the evidence ids and the times. Only the generator and the prompt change between runs.

- Details: `app/evaluation/generation.py` holds the logic; `scripts/eval_generation.py` is a thin CLI built as subparsers (`generate` now; a later task adds `_add_<name>(sub)` plus a branch in `_dispatch`). Command: `python -m scripts.eval_generation generate --name N --generator ollama:qwen3:0.6b --prompt v1 [--retrieval-run rerank_minilm] [--top-k 5] [--questions q001,q011] [--out-dir DIR] [--budget-tokens 4000] [--golden FILE] [--runs-dir DIR] [--force]`. `--out-dir` defaults to `data/eval/gen_runs`; a smoke run can go elsewhere. An existing run file is not overwritten without `--force`.

### Prompt registry

`v1` is a frozen copy of today's prompt text, kept as its own literal (`PROMPT_V1`) in the runner module, so the app can change its own prompt later without changing `v1`. A test pins its sha256. The next task adds `v2` by adding one entry to `PROMPTS`; I did not add it.

- Details: hash of `v1` is `5e940cbed8105d9bc4085891d5d74e4f949c6290e29eb633a05ac74f7260eaa7`. I checked that it equals the app's current `_PROMPT` today, but the test does not compare with `_PROMPT` (it would break when the app changes). The prompt name and hash go into the run meta.

### Generator and the think and seed rules

The generator is written `provider:model`. For Ollama the runner sends `seed: 0` as an option, and no temperature. Thinking is switched off for Qwen3 models and not sent at all for other models.

- Details: the split is at the first colon (`ollama:qwen3:0.6b` gives provider `ollama`, model `qwen3:0.6b`). `OllamaClient` already passes extra keyword arguments into `options`, so `seed` needed no change to `app/llm/ollama.py`. `think` is a constructor setting of that client: `False` when the model name starts with `qwen3`, `None` (field not sent) otherwise, so `gemma3:1b` gets no `think` field. A test builds the real request for both models and checks that. `num_ctx` is `OLLAMA_NUM_CTX` or 8192, as in the app. For Gemini the client takes only a temperature, so no options are sent and the model's own sampling applies. The providers are the app's own `OllamaClient` and `GeminiClient` (built in a small factory in the module, replaceable in tests).

### Evidence

Evidence text is read from Qdrant at run time, kept in memory, and never written. The run file stores only `(paper_id, chunk_index)` for each evidence item that survived the prompt builder's size guard.

- Details: `fetch_chunk_payloads` in `app/evaluation/target.py` now also returns `section`, `page`, `authors`, `year` and `doi` (new optional fields on `ChunkPayload`, all with defaults; malformed values become `None` or an empty tuple). One Qdrant read serves all questions. A chunk missing from Qdrant, a question with no stored hits, or a retrieval run made on another golden file (hash check through the existing `load_runs`) stops the run before any generator call. The marker `[n]` in an answer points at the n-th stored id of that question.

### Timing and failure

One warm-up call runs before the timed calls. Each answer is streamed, and the runner records time to first token and total time in milliseconds. A generation error or an empty answer fails the whole run, and the message names the question id. The file is written once at the end, through a temporary file and a rename, so an interrupted run leaves nothing.

- Details: the warm-up is a short streamed call with the same options, so the model is loaded with the same context size. A warm-up failure is its own error. The citation-rule result (`status`, `says_not_covered`, `cited_numbers`, `bad_numbers`, `uncited_paragraphs`) is stored per question. Run meta: generator provider, model, think, num_ctx, options and seed; prompt name and hash; retrieval run name, golden hash, collection, top_k, score kind; evidence budget; git version; question count; whether it is a subset; creation time; a note that the golden set is LLM-labelled. `load_gen_run` reads a file back for later tasks.

## Numbers

One real smoke run, not part of the test suite. Nothing else heavy was running (the timing lock file was held during it and removed after). Both services were up.

| Item | Value |
|---|---|
| Command | `generate --name smoke_t4 --generator ollama:qwen3:0.6b --prompt v1 --questions q001,q048`, output in the scratchpad |
| Output file | `C:\Users\sebas\AppData\Local\Temp\claude\8ef53501dc8e147d\649c1cad-941f-460a-aa1a-9b9c1db68005\scratchpad\gen_runs\smoke_t4.json` (not committed, not in the repo) |
| File shape | header `meta`, then one JSON line per question (id, type, evidence ids, answer, `first_token_ms`, `total_ms`, `citation_check`) |
| q001 (on-corpus) | 5 evidence items, first token 20.3 s, total 28.4 s, 363 characters |
| q048 (off-corpus) | 5 evidence items, first token 16.0 s, total 40.4 s, 1588 characters |

What the two answers look like:

- q001: sane. It states beam size 3 and quotes the sentence it found, which is the right fact for this question. It has no `[n]` markers, so the citation rule says `no_markers` (expected: the old prompt does not ask for markers).
- q048: not sane for an off-corpus question. It answers about fairness methods and invents a list instead of saying the papers do not cover it. The citation rule says `bad_marker`, because it copied reference numbers such as `[32]` from the paper text. This is the behaviour the new prompt (`v2`) is meant to fix.

The times are long (16 to 20 s before the first token) because the prompt holds 5 long chunks and the model runs on CPU. They are single samples, so read them as a rough scale only. The real speed check is a later task.

## Checks run

| Command | Outcome |
|---|---|
| `./.venv/Scripts/pytest.exe tests/test_eval_generation.py tests/test_eval_target.py tests/test_eval_runner.py -q` | 236 passed |
| `./.venv/Scripts/ruff.exe check tests/test_eval_generation.py app/evaluation scripts/eval_generation.py` and `ruff format` on my files | passed, formatted |
| `./.venv/Scripts/mypy.exe app/` | success, 47 files, no issues |
| Smoke run (see Numbers) | worked, 2 answers written |

- Details: `tests/test_eval_generation.py` (33 tests) covers: the v1 hash pin; registry has only `v1`; unknown prompt; generator spec parsing; the think rule at request level (`think: false` for Qwen3, no `think` field for gemma3, `seed` present, no temperature); `seed: 0` on every call; all meta fields; run-file shape with a check that none of the sentinel chunk texts, titles or authors appear in the file; the prompt equals the app builder's output with the v1 template; warm-up first and once; `top_k` cut; budget guard shrinking the evidence list and the marker check using the surviving count; `--questions` subset and unknown id; a not-covered answer; refusal to overwrite without `--force`; golden-hash mismatch (no generator call); empty answer; generator error; interrupted run (`KeyboardInterrupt`); warm-up failure; missing chunk; no stored hits; no temporary file left; bad run file; the extended payload fields; the CLI exit codes 0 and 1. The existing target and runner tests passed unchanged. I did not run the whole test suite (brief rule), nor bandit or pip-audit. One earlier combined test run that also included `tests/test_eval_compare.py` ran past the 2 minute tool limit (cause not investigated, probably the bootstrap tests or CPU load from other agents); the same files without it finish in about 3 seconds.

## Differences from the plan

- Two small additions: `--force` (refuse to overwrite an existing run file by default), and `--budget-tokens`, `--runs-dir`, `--golden` options for testing and reuse. A question with fewer stored hits than `top_k` is allowed (it uses what is stored); zero stored hits is an error.
- `v2` is not in the registry yet, as agreed (the next prompt task adds it).
- Otherwise none. `tests/test_eval_target.py` needed no change.

## Needs the owner

Nothing blocks the next task. Two notes for later tasks:

- Qwen3 `think` is decided by the model name prefix `qwen3`. If a speed-check model with a thinking mode has another name (for example `deepseek-r1`), add its prefix to `THINKING_MODEL_PREFIXES`. `gemma3:1b` needs nothing.
- The old prompt makes the 0.6b model copy bracketed reference numbers from the paper text (q048 gave `[32]`). The citation rule counts these as `bad_marker`, which is correct for scoring, but expect many of them in the `v1` runs.

## Files changed

- `app/evaluation/generation.py` (new)
- `scripts/eval_generation.py` (new)
- `app/evaluation/target.py` (`ChunkPayload` and `fetch_chunk_payloads`: section, page, authors, year, doi)
- `tests/test_eval_generation.py` (new)
- `docs/phases/11-generation-safety-eval/3-execute-T4.md` (this report)
