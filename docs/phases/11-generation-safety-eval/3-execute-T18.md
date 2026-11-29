# LangSmith upload of a judged run (T18)

## Result

Done, tested only with stand-ins. Nothing was sent to the real LangSmith service.

- Details: new command `python -m scripts.eval_generation upload --run <name>`.

## What was built or measured

The command copies an already scored run to LangSmith (a hosted service for browsing results). It first copies the question set, then creates one experiment with the stored answers and stored scores. It asks no model for anything.

| Step | Behaviour |
|---|---|
| No key, or an empty key | Stops with exit code 1 and names the key |
| Run incomplete, scores missing or outdated, question file changed or not committed | Stops before anything is sent |
| Copy fails during the upload | Exit code 1 |
| Sent | Question id and text with the question set's labels, stored answer, five scores, chosen run details |
| Not sent | Paper text, judge reasons, model reasoning |

- Details: the five scores are the four stored judge answers plus "answer passes", computed from them with the existing rule. Code in `app/evaluation/langsmith_eval.py`, `app/evaluation/langsmith_sync.py`, `scripts/eval_generation.py`.

## Checks run

The new tests use a fake LangSmith client.

- Details: `pytest tests/test_eval_sync.py tests/test_eval_generation.py tests/test_eval_judge.py tests/test_eval_runner.py` gave 314 passed; ruff, mypy and bandit clean. The lead later ran the command with an empty key and a closed local address: exit 1, message names the key.
- Details: the agent's first edits were refused because its task claim had not registered. In the same batch it also sent a shell append to one of its own files, which would have gone around that check. The command failed on a syntax error and wrote nothing.

## Differences from the plan

None.

## Needs the owner

The real upload is yours to run. Read two points first.

- Details: the LangSmith library adds git details (commit author name and email, remote address, branch) to the experiment. A score upload that fails in a rare path may not give exit code 1, so check that the experiment shows 65 rows with 5 scores each.
- Details: the check step "unset the key" is unsafe, because the script loads `.env`. Use an empty value: `LANGSMITH_API_KEY= ./.venv/Scripts/python.exe -m scripts.eval_generation upload --run occ_occ-rag-0.6b` (Git Bash).

## Files changed

- `app/evaluation/langsmith_eval.py`, `app/evaluation/langsmith_sync.py`, `scripts/eval_generation.py`, `tests/test_eval_sync.py`
