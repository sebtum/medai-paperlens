# OCC answers and the real grounding check in the app (T14)

Done. The app streams OCC's reasoning, then the answer with source numbers, and "grounded" now means the answer passes the source-number check. The support check was left out, as you decided.

## Result

An answer is marked grounded only when its source numbers are valid.

- Details: the model name decides the format. OCC gets its own layout; every other model keeps the current prompt. The new stream event `reasoning` comes before the first answer piece. The final event is the authoritative answer and carries the `[n]` markers.
- Details: the debug field `grounding` says why an answer is or is not grounded: `ok`, `not_covered`, `no_markers`, `bad_marker`, `uncited_paragraph`, `no_evidence`, `truncated`, `error` or `refused`.

## What was built or measured

A new test compares the code with the agreed list of stream events and debug fields.

- Details: `tests/test_stream_contract.py` checks `contracts/query-stream-events.json`. Debug fields `answer_model`, `grounding` and `references` are on every response. Tests now block any real model call.

## Numbers

One live run on the Windows Ollama after the three tasks were combined. It shows the wiring works; it says nothing about answer quality.

- Details: a question the papers answer gave "3 [1]", grounded, about 35 s in total (generate step 23 s). A question the papers do not cover gave the fixed "not covered" sentence. A personal-advice question was refused with no reasoning and no answer pieces.

## Checks run

All gates passed.

- Details: `pytest tests/` 1303 passed; `ruff check .` and `ruff format --check` clean; `mypy app/` no issues; `bandit -r app/` exit 0; `pip-audit` no known vulnerabilities; contract check pass. The full Docker run was not done.

## Differences from the plan

One test file outside the task needed a small change.

- Details: `tests/test_retrieval.py` now replaces the answer model too, and its fake answer carries `[1]`. Some existing assertions changed because the meaning of "grounded" changed.

## Needs the owner

One point to accept or change: with tracing switched on, the reasoning is sent to LangSmith.

- Details: LangSmith tracing is off unless you enable it. The traced model call records the whole OCC output. Nothing is written to files or logs.

## Files changed

- `app/workflow/generate.py`, `validate.py`, `state.py`, `graph.py`, `grounding.py`
- `app/models/query.py`, `app/api/routes/query.py`
- `tests/conftest.py`, `test_workflow.py`, `test_query.py`, `test_query_stream.py`, `test_grounding.py`, `test_stream_contract.py` (new), `test_retrieval.py`
