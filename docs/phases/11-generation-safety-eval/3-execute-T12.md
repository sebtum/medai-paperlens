# T12: support checker and the two-model spike

## Result

Done. The code that checks whether a cited chunk supports each sentence is built and tested. Both candidate models were downloaded and measured, and both work. No quality comparison was made yet; that is a later task.

## What was built or measured

The support checker reads each cited sentence of an answer together with the chunk it cites, and a language model says whether the chunk backs the sentence up. A sentence counts as supported only when the top verdict is "entailment" (the chunk implies the sentence).

- Details: `SupportChecker` in `app/workflow/grounding.py`, next to the existing citation rule (unchanged). `await checker.check(answer, citations)` returns a `SupportResult`.
  - Sentences come from the same splitter as the citation rule. Markers like `[2]` are removed from the sentence (the hypothesis). The premise is the cited chunk's `excerpt`. With several markers, the pair with the highest entailment probability decides.
  - Skipped: the fixed "not covered" sentence and sentences with no marker (the citation rule judges those). A sentence whose markers all point outside the evidence, or at an empty chunk, gets no label and counts as unsupported.
  - Per sentence: `label`, `supported`, `best_chunk`, `entailment` (probability) and `gap` (top class probability minus the second one). `SupportResult` has `sentences`, `unsupported`, `all_supported`, `checked`, `close_calls` (gap under 0.1, constant `CLOSE_CALL_GAP`).
  - An answer with nothing to check (empty, or no markers) gives `all_supported` true and `checked` 0. That is on purpose: the citation rule judges that case. The caller must look at `checked`.
  - The model loads on the first `check()`, inside a worker thread, never at import or construction. `sentence_transformers` is imported only inside the loader, so importing `grounding.py` stays light.
  - A load error or a predict error (also a model output of the wrong shape) raises `SupportCheckError`, with the original error attached. A failed load is remembered for 60 seconds (like the reranker), so a broken model is not retried on every request. The caller catches `SupportCheckError` and falls back.
  - The model output is raw scores, so they go through a softmax. Class order comes from the model's config, with the known order (contradiction, entailment, neutral) as a fallback.
  - `get_support_checker()` returns one shared instance; `reset_support_checker()` is for tests. The default model constant is the xsmall one; it is not an adoption, the owner picks the model at the review.
- The spike (script kept outside the repository) loaded both models, timed them, and counted token lengths of all 595 stored chunks. Chunk text was read in memory only. Result: `data/eval/reports/gen-support-spike.md`.

## Numbers

| | xsmall | small |
|---|---|---|
| Licence | Apache 2.0 | Apache 2.0 |
| Weights size | 283 MB | 568 MB |
| Load time from cache | 9.2 s | 8.5 s |
| Chunks longer than 512 tokens | 0 of 595 | 0 of 595 |

- Details: the longest chunk is 480 tokens (median 312). A chunk plus a sentence must fit in 512, so a 40-token sentence would cut 0.8 percent of chunks and a 60-token sentence 5.7 percent. The first load took 175 s and 346 s because of the download. Load times are single runs on a shared CPU. Scoring 30 short pairs took 0.72 s and 0.94 s. The real per-answer timing belongs to the later measurement task.
- A smoke run with the real xsmall model on two invented sentences: correct claim gave entailment (0.97), wrong claim gave contradiction. It shows the code path works; it is not an accuracy number.

## Checks run

- `./.venv/Scripts/pytest.exe tests/test_grounding.py -q`: 95 passed (all earlier tests plus the new ones).
- `./.venv/Scripts/ruff.exe check app/workflow/grounding.py tests/test_grounding.py`: all checks passed.
- `./.venv/Scripts/mypy.exe app/`: 1 error, in `app/workflow/graph.py` line 33 (LangGraph `add_node` overload). That file belongs to the safety task running in parallel, not to this task. `grounding.py` has no mypy errors.
- Not run: the full test suite (as instructed), bandit, pip-audit.
- The timing lock file was created for the spike run and removed afterwards.

## Differences from the plan

- The old plan block lists `app/evaluation/generation.py` and `gen-support.md` for T12; the re-plan moved the measurement to a later task, so they are untouched here.
- The plan says `SupportChecker` is a Protocol. I made it the concrete class, because the scenario and the task text say "SupportChecker.check". Tests use a fake model through the `loader` argument. A Protocol can be added later if the app needs to inject a fake.
- The "autouse fixture blocks real NLI loads" lives in `tests/test_grounding.py` only, as asked. A conftest-wide one is for the later tasks.

## Needs the owner

- Nothing now. Later: pick the model (xsmall is half the size and loads about as fast). That decision needs the measurement task.

## Files changed

- `app/workflow/grounding.py`
- `tests/test_grounding.py`
- `data/eval/reports/gen-support-spike.md`
- `docs/phases/11-generation-safety-eval/3-execute-T12.md`
