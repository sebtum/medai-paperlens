# Phase 11, T1: Gemini model names and structured output

## Result

Done. The Gemini default model is now `gemini-3.5-flash-lite` in all code and config files I own. `GeminiClient.generate_structured` now works and returns a checked, typed answer. One real call to the model succeeded.

## What was built or measured

The Gemini client can now be asked for a typed verdict, and the old deprecated model name is gone from the code.

- Details: `app/llm/gemini.py`
  - New constant `DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"`, imported by `app/llm/factory.py` and by `default_rewrite_model` in `app/evaluation/runner.py`. One place defines the default.
  - `generate_structured(prompt, response_model, *, temperature=None, **kwargs)` sends `response_mime_type="application/json"` and `response_json_schema=response_model.model_json_schema()`, then validates the reply with `model_validate_json`. The signature matches the provider interface in `app/llm/base.py` (extra keyword arguments still accepted).
  - New error `StructuredOutputError` (a `ValueError`). It is raised when the reply is empty, is not JSON, or does not fit the model. The message names the model and the response class, and the count of validation errors; it does not repeat the reply text.
  - `generate` and `stream` now pass `temperature` to the SDK when given. When it is not given, no config is sent, so behaviour is unchanged.
  - The SDK takes the config as a plain dict. I read the installed SDK's `GenerateContentConfig` fields (`temperature`, `response_mime_type`, `response_json_schema`) before writing this. `response_json_schema` takes a standard JSON schema; the other option, `response_schema`, takes an OpenAPI subset, so I used the first.
  - `generate_structured` is also traced (`@traceable`) like the other two calls; tracing stays off unless `LANGSMITH_TRACING=true`.

## Numbers

One manual call, not part of the test suite.

| Item | Value |
|---|---|
| Model | `gemini-3.5-flash-lite` |
| Date | 2026-11-22 |
| Prompt | "Return ok=true" (generic, no project details) |
| Schema | one model with one boolean field `ok` |
| Temperature | 0.0 |
| Result | `Tiny(ok=True)`, no error |

Details: the key was loaded from `.env` by python-dotenv and was never printed. The model name was passed explicitly in the script, so the call did not depend on `GEMINI_MODEL`. The script was in the scratchpad, not in the repo.

## Checks run

| Command | Outcome |
|---|---|
| `./.venv/Scripts/ruff.exe check app/llm app/evaluation/runner.py tests/test_gemini.py tests/test_llm_factory.py` | passed |
| `./.venv/Scripts/ruff.exe format` on the four files I changed | one file reformatted |
| `./.venv/Scripts/mypy.exe app/` | passed, 45 files, no issues |
| `./.venv/Scripts/pytest.exe tests/test_gemini.py tests/test_llm_factory.py tests/test_eval_runner.py -q` | 136 passed |

- Details: the new `tests/test_gemini.py` uses a fake SDK client object and never imports `google-genai`. It covers: default model name; no config when no temperature; temperature passed through for `generate` and `stream`; JSON mime type, schema and temperature sent by `generate_structured`; temperature left out when not given; five bad replies (not JSON, wrong type, missing field, empty string, `None`) each raising `StructuredOutputError`; use outside the context manager raising `RuntimeError`. `tests/test_llm_factory.py` gained two tests: default model is flash-lite, and `GEMINI_MODEL` overrides it. The whole test suite was not run, as the brief says.

## Differences from the plan

- The `google-genai` package was not installed in the venv. I installed the declared optional extra with `./.venv/Scripts/pip.exe install "google-genai>=1.0.0"` (got version 3.6.1, plus its dependencies such as `google-auth` and `cryptography`). This only affects the local venv, needed for the manual call; `pyproject.toml` is untouched and no new dependency was added to the project. The tests do not need it.
- Otherwise none.

## Needs the owner

- The local `.env` has `GEMINI_MODEL=gemini-2.5-flash-lite` (an older flash-lite name). It overrides the new default for the app and for the eval rewrite. I did not edit `.env`. Change it to `gemini-3.5-flash-lite` (or delete the line) before the judge runs, otherwise the app generator uses the old model. The judge task names its model explicitly, so it is not affected.
- Other places that still say `gemini-2.5-flash`, in files I do not own. They are for the docs task:
  - `docs/adr/0016-optional-hosted-llm-provider.md` line 34: done by the orchestrator (default updated, short addendum added at the end). Details: the ADR keeps its original text; the addendum records the new default and why.
  - `plan_llm_model_decision.md` lines 130 and 156: left as is on purpose. It is an old root plan file kept as history (it describes the state when it was written).
  - `docs/phases/11-generation-safety-eval/1-discuss.md` and `2-plan.md` (history, deliberately mention it).
  - `README.md` and `CLAUDE.md`: no match found for this name.

## Files changed

- `app/llm/gemini.py`
- `app/llm/factory.py`
- `app/evaluation/runner.py`
- `.env.example`
- `docs/architecture.md`
- `tests/test_gemini.py` (new)
- `tests/test_llm_factory.py`
