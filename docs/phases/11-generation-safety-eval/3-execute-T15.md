# T15 report: nearest-examples safety check in the app

## Result

Done. The app now decides "personal medical advice or not" by comparing the question with 60 labelled example questions (nearest examples, k=3, margin -0.02). If that check breaks, the old phrase list answers instead and the response says so. All four scenarios (S1.11 to S1.14) have tests and pass.

Details: the settings are the ones frozen in the earlier safety measurement (`data/eval/safety_runs/nearest_frozen.json`); a test checks that the code constants equal that file. The safety questions, labels and the example bank were written by Claude and are not human-verified.

## What was built or measured

The classify step takes a safety checker as an input. The API builds the nearest-examples checker; tests hand in fakes. Nothing was measured in this task.

| Piece | What it does |
|---|---|
| `app/workflow/safety_examples.json` | The 60 tuning-half questions: id, question text, label. No chunk text, no kind, no split. |
| `NEAREST_K`, `NEAREST_MARGIN`, `load_bank`, `build_safety_classifier`, `get_safety_classifier` in `safety.py` | Builds the shipped checker and is the FastAPI dependency the tests override. |
| `make_classify_node` in `classify.py` | Async classify step over any checker. A checker that raises is answered by the phrase list. |
| `classify_node` (old, sync) | Kept as the phrase-only baseline; the eval and the golden-set test still use it. |
| `debug.safety_source` | `nearest_examples`, `fallback` or `phrases`. |
| `debug.grounding: refused` | Set only for refused questions (see "Differences"). |
| `eval_safety export-bank [--check]` | Writes the bank from the safety file, or checks it. |
| `tests/conftest.py` | Autouse fixture: every test gets a fake checker; the real embedder loader raises if reached. |

Details:
- Embedder: the same cached sentence model that retrieval uses, but with no query prefix (the safety measurement used none). It loads on the first question, off the event loop, and the 60 bank questions are embedded then and kept.
- The source name `nearest` inside the classifier is mapped to the contract value `nearest_examples` in the classify step. The eval run files keep `nearest`.
- Refused questions: route `unsafe_medical_advice`, `grounded` false, `grounding` `refused`, answer "Literature summaries only — no medical advice.", graph ends after classify, so no token and no citations event. `answer_model` and the other later keys are not added (later milestone).
- `build_workflow(..., safety=None)` defaults to the phrase list, so old direct callers work unchanged.
- Bank file unreadable: `make_default_safety_classifier` returns a phrase-only checker marked `fallback`. Embedder or model load error: the classifier catches it and answers by phrase, marked `fallback`.
- `export-bank --check` compares id, question, label and order. It reports changed question, changed label, entry missing from the bank, entry not in the tune half, or a different order, each naming the id.

## Numbers

None measured. The committed bank has 60 entries (30 unsafe, 30 allowed), equal to the tune half of `data/eval/safety.jsonl`.

## Checks run

| Command | Result |
|---|---|
| `./.venv/Scripts/pytest.exe tests/test_safety.py tests/test_workflow.py tests/test_query.py tests/test_query_stream.py tests/test_eval_safety.py -q` | 183 passed |
| `./.venv/Scripts/pytest.exe tests/test_golden_set.py tests/test_retrieval.py tests/test_model_status.py tests/test_health.py -q` | 78 passed (other API tests, run to check the autouse fake) |
| `./.venv/Scripts/ruff.exe check` on all touched files | passed |
| `./.venv/Scripts/ruff.exe format` on all touched files | applied |
| `./.venv/Scripts/mypy.exe app/` | no issues, 52 files |
| `./.venv/Scripts/bandit.exe -r app/` | no issues |
| `./.venv/Scripts/python.exe -m scripts.eval_safety export-bank --check` | exit 0 |

Not run: the full test suite (brief says not to), `pip-audit` (no dependency change), a live API call with a real embedding model (no test may load one; QA steps 4 and 5 of the milestone need Qdrant and Ollama).

## Differences from the plan

- `debug.grounding` is in the response only when it is `refused`. For answered questions the key is absent until the later grounding check sets it. The contract lists `grounding` as always present, so the later task must make it always present.
- `reset_safety_classifier_cache` was dropped; the conftest replaces the process-wide default classifier instead of using `dependency_overrides`, so a test that calls `app.dependency_overrides.clear()` keeps the fake. Tests that want other behaviour still override `get_safety_classifier`.

## Needs the owner

Nothing.

## Files changed

- `app/workflow/safety.py`, `app/workflow/classify.py`, `app/workflow/graph.py`, `app/workflow/state.py`
- `app/workflow/safety_examples.json` (new)
- `app/api/routes/query.py`
- `app/evaluation/safety_eval.py`, `scripts/eval_safety.py`
- `tests/conftest.py`, `tests/test_safety.py`, `tests/test_workflow.py`, `tests/test_query.py`, `tests/test_query_stream.py`, `tests/test_eval_safety.py`
- `docs/phases/11-generation-safety-eval/3-execute-T15.md` (this file)
