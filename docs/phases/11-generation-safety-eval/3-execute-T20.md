# Phase 11, T20: OCC format module and runner support (report)

## Result

Done. The app now has one module that builds the OCC prompt, reads the model's output and adds the `[n]` source markers, and the eval runner can run it with `--prompt occ` and `--dump-reasoning`. The OCC model licence is MIT, so this use is allowed. The saved old traces were found and replayed: the new parser gives the same results as the scratch scripts, with two small differences that are explained below.

- Details: new file `app/workflow/occ_format.py` (the pinned interface from the plan: `build_occ_prompt`, `parse_occ_output`, `OccAnswer`, `OccStreamSplitter`, `is_occ_model`, `OCC_NUM_PREDICT`, `OCC_TRUNCATED_ANSWER`, `OCC_REFERENCE_RULE_VERSION`, plus helpers `extract_references`, `add_markers`, `OCC_WARMUP_PROMPT`). Scenarios S1.1 to S1.10 are covered by tests. The OCC run itself (65 questions) is a later task.

## What was built or measured

### The OCC format module

The module copies the scratch wrapper, so the behaviour measured in experiments 10c and 10d carries over. It reuses the existing budget guard, `GenerationPrompt`, `NOT_COVERED_SENTENCE` and `check_citations`; nothing is duplicated.

- Prompt: `<|query_start|>Q<|query_end|>`, then one `<|source_start|><|source_id|>N title — section (p. page)` block per evidence item, with the excerpt, ending in `<|source_end|>`.
- Output: the answer is the text after the last status word (`ANSWERABLE` or `UNANSWERABLE`). `UNANSWERABLE`, or a short refusal phrase, becomes the fixed not-covered sentence.
- No status word means the model hit its 1536-token cap: status `truncated`, answer "The model did not finish its answer."
- Sources: read from the model's source analysis with the strict rule (a line counts only if it quotes at least 15 characters or says "directly answers" / "explicitly states" and so on). They are added as `[1][3]` at the end of every paragraph. No source found means no markers.
- Streaming: the splitter switches from reasoning to answer at the first status word, also when the word arrives in two tokens (letters that might start a status word are held back for one token).
- Details: the strict rule is the scratch extractor run with `STRICT` on. I wrote it as "a numbered line counts only if it matches the positive phrases" and dropped the unused negative-word pattern; this is logically the same (checked in the replay). `OCC_REFERENCE_RULE_VERSION = "strict-1"`. An empty answer after the status word is also marked `truncated` (the plan did not say; the model did not finish). A refusal phrase after `ANSWERABLE` keeps status `answerable` and the not-covered answer, so the eval records what the model said and the citation rule shows `not_covered`. The scratch parser also had a path for the special answer tokens `<|answer_start|>`; Ollama never prints them (0 of 117 saved outputs had them), so only stray special tokens are stripped.

### Runner and CLI

- `--prompt occ` is a valid choice. It is not added to the `PROMPTS` registry (an existing test pins that to `v1` and `v2`); it has its own name and hash constant.
- Run meta for an OCC run: prompt `occ` with its sha256, `answer_format: "occ"`, `reference_rule_version`, `generator.num_predict: 1536` (also in `generator.options`), and no `think` field. The warm-up call uses the OCC layout.
- Each answer in the run file records `occ_status` and `references`. The file never holds reasoning text or chunk excerpts (a test plants an invented sentinel in the reasoning and searches the file for it).
- `--dump-reasoning <dir>` writes `<dir>/<run name>_reasoning.jsonl` (id, status, references, reasoning, one line per question). A folder inside the repository (or the repository root, or a relative path that resolves into it) is refused with exit 1 and a message saying the folder must be outside the repository, before any model call, and no run file is written. It is also refused without `--prompt occ`.
- Details: the OCC prompt needs an `ollama:` generator (it raises a clear error otherwise). `think` is forced to off-the-wire (`None`) for OCC runs even with a qwen model name. The reasoning file is written just before the run file, only after every question succeeded. Plain runs (`v1`, `v2`) are unchanged: their meta and answer lines have no new keys.

### Licence check

| Item | Result |
|---|---|
| `occ-ai/OCC-RAG-0.6B` | MIT, base model `Qwen/Qwen3-0.6B-Base`; no usage restriction on the card |
| `occ-ai/OCC-RAG-0.6B-GGUF` | MIT ("inherited from the base model"); Q4_K_M listed (0.40 GB) |

MIT allows research, evaluation, shipping in the app and redistribution. The only request is to cite the work, which is not binding. I read the two Hugging Face model cards through a web fetch; I did not read the licence file itself.

### Replay of the saved traces (local only)

The old raw traces still exist in the old session scratch folder: three files of 39 outputs for OCC-RAG (0.6B perfect evidence, 1.7B perfect evidence, 0.6B real retrieval). I ran them through `parse_occ_output` and compared with the scratch extractor. Nothing from them was written to any committed file. Counts only:

| Check | 0.6B perfect | 1.7B perfect | 0.6B real |
|---|---|---|---|
| Outputs | 39 | 39 | 39 |
| Status answerable / unanswerable / truncated | 22 / 16 / 1 | 16 / 9 / 14 | 20 / 16 / 3 |
| Answered outputs where references equal the scratch result | 22 of 22 | 15 of 16 | 19 of 20 |
| Answer text equals the scratch `clean` text (markers removed; refusals included) | 38 of 38 | 25 of 25 | 36 of 36 |
| Streaming split (5-character tokens) equals the batch split | 22 of 22 | 16 of 16 | 20 of 20 |

- The three differences: all in the references of two outputs (one in the 1.7B run, one in the real 0.6B run). The scratch extractor read the whole raw text, including the answer, and a numbered line in the answer text rejected source 1. The app reads only the reasoning, so it finds source 1 there. This is the intended behaviour (an answer such as "1,048 slides ..." must not be read as a source line). The earlier measured numbers (experiment 10d) came from the whole-text reading, so they may differ by these 2 answers in 117.
- Truncated outputs: the scratch code passed the raw text on as the answer; the new code answers with the fixed "did not finish" sentence, as the plan says.

## Numbers

| Number | Meaning |
|---|---|
| 115 | tests passed in the two test files (61 in `test_occ_format.py`, 54 in `test_eval_generation.py`, of which 17 new test functions, one run three times with different folders) |
| 117 | saved OCC outputs replayed |
| 2 of 58 | answered outputs where the references differ from the scratch result (reason above) |

Replay counts come from the old model runs and the LLM-made golden set; the golden set is LLM-labelled by Claude, not human-verified.

## Checks run

| Command | Result |
|---|---|
| `./.venv/Scripts/pytest.exe tests/test_occ_format.py tests/test_eval_generation.py` | 115 passed |
| `./.venv/Scripts/ruff.exe check` on the five owned files | all checks passed |
| `./.venv/Scripts/ruff.exe format --check` on the five owned files | already formatted |
| `./.venv/Scripts/mypy.exe app/` | 1 error, in `app/workflow/graph.py:33` (`add_node` overload), a file owned by the safety task that is edited at the same time; no error in my files |

- Not run: the full test suite, bandit, pip-audit (the brief says the orchestrator runs them).
- Honest note on the timing lock: `.workflow/timing.lock` (owned by the support-check spike) existed when I ran one quick pytest run of `test_occ_format.py` (0.5 s) and a small replay script. I did not notice the lock before I ran them. After that I waited until the lock was gone before running the final pytest and mypy.

## Differences from the plan

- `--prompt occ` is a CLI choice and a name constant (`OCC_PROMPT_NAME`), not an entry in `PROMPTS`, because `test_registry_has_v1_and_v2` pins the registry. `PROMPT_CHOICES` is the list the CLI uses.
- References are read from the reasoning only (before the status word), not from the whole output as the scratch script did (see the replay).
- An empty answer after a status word is `truncated`; the special `<|answer_start|>` path of the scratch parser was left out (never occurs with Ollama).
- Meta layout choice: `answer_format` and `reference_rule_version` are top-level meta keys; `num_predict` is in `meta.generator`.

## Needs the owner

Nothing. One coordination point for the app task (T14), under "Problems" in the hand-off: `app/workflow/occ_format.py` imports from `app/workflow/generate.py` (the budget guard and `GenerationPrompt`), so `generate.py` must not import `occ_format` at the top of its file before those names are defined (import it inside the function or at the bottom), or the two modules import each other in a circle.

## Files changed

- `app/workflow/occ_format.py` (new)
- `app/evaluation/generation.py`
- `scripts/eval_generation.py`
- `tests/test_occ_format.py` (new)
- `tests/test_eval_generation.py`
- `docs/phases/11-generation-safety-eval/3-execute-T20.md` (this report)
