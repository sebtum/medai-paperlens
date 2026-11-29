# Docs and cleanup (T19)

## Result

Done. The main documents describe the new setup and the old review-sheet script is gone.

- Details: `scripts/eval_llm.py` deleted; nothing imported it.

## What was built or measured

The readme, the project instructions, the architecture page and the roadmap now match the code. The roadmap marks the phase done on its branch, not yet merged, and lists the open follow-ups.

- Details: `README.md`, `CLAUDE.md`, `docs/architecture.md`, `docs/roadmap.md`; docstrings in `scripts/llm_bench/`.

## Checks run

The old script's name appears nowhere outside the phase folders and decision records.

- Details: `git grep -n eval_llm -- ':!docs/phases' ':!docs/adr'` gives no hits. `pytest tests/` 1335 passed; `ruff check .` clean. Documented evaluation commands were parsed with the real argument parser (agent's check).
- Details, not verified: the readme says Windows PowerShell may remove a variable set to an empty value. The agent's attempt to test this was denied by the permission check and was not retried.

## Differences from the plan

The lead changed four files outside this task's list.

- Details: `.env.example` and `docs/benchmarks.md` still named the old script; docstrings in `app/workflow/safety.py` and `app/evaluation/safety_eval.py` still said the safety record was "to come".

## Needs the owner

Nothing.

## Files changed

- `README.md`, `CLAUDE.md`, `docs/architecture.md`, `docs/roadmap.md`
- `scripts/eval_llm.py` (deleted), `scripts/llm_bench/__init__.py`, `fixtures.py`, `providers.py`
- Lead: `.env.example`, `docs/benchmarks.md`, `app/workflow/safety.py`, `app/evaluation/safety_eval.py`
