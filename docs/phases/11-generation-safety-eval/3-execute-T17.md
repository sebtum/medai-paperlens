# Separate answer model in the app (T17)

Done. The app now writes answers with OCC-RAG-0.6B and still rewrites questions with the small Qwen model. The Docker Ollama can download OCC.

## Result

The answer step and the rewrite step each have their own model setting. When both names are equal, the app uses one model only.

- Details: new setting `OLLAMA_ANSWER_MODEL`; unset or empty means `hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M`. With `LLM_PROVIDER=gemini` the setting is ignored.

## What was built or measured

Start-up, the model status page and Docker Compose now cover both models.

- Details: OCC calls carry `num_predict` 1536 and no `think` field. `GET /model/status` reports both models and is warm only when both are. Compose treats Ollama as healthy only when both models are present, with a 60 minute window for a slow first download.
- Details: the Ollama prompt cache (a memory store of past prompts) is off in Compose by default (`LLAMA_ARG_CACHE_RAM=0`). A host Ollama needs the same variable set in the operating system.

## Numbers

These come from one live check in the Docker Ollama, version 0.34.0.

- Details: OCC download 396 MB. The two loaded models took about 1.5 GB and 1.4 GB, and the container sees 4.8 GiB in total. The log says the prompt cache is disabled with the value 0 and enabled with 8192.

## Checks run

The task tests and the related tests passed.

- Details: task tests 51 passed; 11 related test files 525 passed (before the generate step changed); `ruff check`, `ruff format --check`, `mypy app/`, `bandit` clean; `docker compose config -q` and `sh -n` ok. Live: download, both warm-ups, one invented prompt. The full `docker compose up` was not run.

## Differences from the plan

None.

## Needs the owner

Nothing. Watch memory during the full Docker run.

- Details: the start script still stops if a model download fails (for example offline), even when the models are already there. It now depends on two download sites.

## Files changed

- `app/llm/factory.py`, `app/llm/ollama.py`, `app/main.py`, `app/api/routes/model.py`
- `scripts/start_ollama.sh`, `docker-compose.yml`, `.env.example`
- `tests/test_llm_factory.py`, `tests/test_model_status.py`, `tests/test_llm_stream.py`
