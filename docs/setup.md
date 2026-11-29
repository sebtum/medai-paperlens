# Setup and configuration

Full setup reference. The short version is in the [README](../README.md#quick-start).

## Running with Docker Compose

The easiest way to run the full stack — no manual setup required:

```powershell
docker compose up --build
```

This starts Qdrant, Ollama, a one-shot ingest job that loads the paper corpus
into Qdrant, the FastAPI backend, and the Streamlit UI, all wired together
automatically. The first run takes a few minutes or more (model downloads); later
runs are faster since the Qdrant/Ollama/embedding caches persist in Docker volumes.

About the two Ollama models:

- The start script (`scripts/start_ollama.sh`) pulls both: `qwen3:0.6b` and the
  answer model `hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M` (396 MB). It stops if a
  download fails, for example offline, even when the models are already there.
- Ollama counts as healthy only when both models are present. A slow first download
  has an hour before failed health checks count.
- Compose sets `LLAMA_ARG_CACHE_RAM=0` by default (Ollama's prompt cache off).
- In one live check the two loaded models took about 1.5 GB and 1.4 GB of memory.
  The full stack with both models has not been run end to end in a recorded check.

The ingest job mounts `data/parsed/` read-only. On a fresh clone that folder is
empty, so only the abstracts are indexed (one chunk per paper). For full-text
retrieval, build the parsed cache on the host first; see
[Full-text corpus](#full-text-corpus).

Once it's up:

- UI: http://localhost:8501
- API: http://localhost:8000 (`/health`, `/query`, `/query/stream`)
- Qdrant dashboard: http://localhost:6333/dashboard

Stop everything with `docker compose down` (add `-v` to also wipe the cached
model/data volumes).

## Full-text corpus

The repository holds only small manifests (`data/papers/*.json`: metadata,
abstract, versioned `arxiv_id` and `pdf_url`). The full text is built on the
host in three steps; PDFs and the parsed cache are gitignored.

```powershell
# 1. Download the arXiv PDFs to data/pdfs/ (skips existing files, --force re-downloads)
.\.venv\Scripts\python.exe -m scripts.download_papers

# 2. Parse them with Docling into data/parsed/<paper_id>.json
#    Needs the optional `pdf` extra (uv sync --extra pdf); the first run downloads
#    the layout and table models, and a paper takes from about a minute to four.
.\.venv\Scripts\python.exe -m scripts.parse_papers   # --only <paper_id>, --force

# 3. Chunk, embed and index into Qdrant (add --overwrite to re-index from scratch)
.\.venv\Scripts\python.exe -m scripts.ingest
```

Parsing runs only on the host: the Docker image has no Docling, only the chunker
(`docling-core`). A paper without a parsed file falls back to its abstract, with
a warning. Two papers are indexed from the arXiv preprint rather than the published
version (`conch`, `cxr_vlm_generation`; see `source_note` in their manifests), so the
full text may differ from the published paper. Ingest is idempotent: re-running it
replaces a paper's chunks, and it recreates the collection if the embedding model
changed. See [ADR-0020](adr/0020-pdf-parser.md),
[ADR-0021](adr/0021-structure-aware-chunking.md) and
[ADR-0022](adr/0022-default-embedder-bge-small.md).

## Running locally (without Docker)

**Requirements:** Qdrant and Ollama must be running locally.

A host Ollama (outside Docker) needs two things:

1. **Both models pulled.** Without the answer model, `/model/status` stays cold and the
   UI blocks the chat (a direct query still returns, with `debug.grounding: error`).

   ```powershell
   ollama pull qwen3:0.6b
   ollama pull hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M
   ```

2. **To keep its memory flat, the operating-system variable `LLAMA_ARG_CACHE_RAM=0`**
   (Compose sets it by default). It turns off Ollama's prompt cache; prompts here do not
   repeat. A host Ollama does not read `.env`. On Windows run
   `setx LLAMA_ARG_CACHE_RAM 0`, then quit Ollama from the tray and start it again.

```powershell
# Start the API server
.\.venv\Scripts\uvicorn.exe app.main:app --reload

# Start the Streamlit UI
.\.venv\Scripts\streamlit.exe run ui/app.py

# Ingest papers into Qdrant
.\.venv\Scripts\python.exe -m scripts.ingest

# Run tests
.\.venv\Scripts\pytest.exe tests/
```

Environment variables (see `.env.example`):

```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:0.6b
OLLAMA_ANSWER_MODEL=hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M
OLLAMA_THINK=false
LLM_PROVIDER=ollama
QDRANT_URL=http://localhost:6333
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
OLLAMA_NUM_CTX=8192
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
# EMBEDDING_QUERY_PREFIX=   (optional, see below)
```

- `EMBEDDING_MODEL`: the embedder for both ingest and queries. The vector size
  comes from the model. Ingest and the API must use the same value; the API logs
  a warning at startup if the indexed `embedding_model` differs. Changing it needs a
  re-ingest (done automatically, since ingest recreates a mismatched collection).
- `EMBEDDING_QUERY_PREFIX`: optional text put in front of queries only, never in
  front of documents, so changing it needs no re-ingest. Unset: `BAAI/bge-*` models get
  `Represent this sentence for searching relevant passages: `, other models get none.
  Set it (to an empty string to switch the prefix off) to override. A non-BGE model
  with its own query instruction needs it set. It is a plain setting, not a secret
  ([ADR-0025](adr/0025-retrieval-defaults-after-eval.md)).
- `RERANKER_MODEL`: the cross-encoder that re-scores the 20 retrieved chunks and keeps
  the best 5 (the "rerank" step). Unset: `cross-encoder/ms-marco-MiniLM-L-6-v2`. Empty or
  `none`: reranking off, the step only keeps the first 5 hits. The model (91 MB of weights)
  downloads from Hugging Face on first use into the Hugging Face cache (the shared
  `huggingface_cache` volume under Compose) and loads on the first request, so that
  request is slower; there is no warm-up at startup. On the evaluation machine reranking
  20 chunks took a median of 1.6 s ([ADR-0026](adr/0026-reranker.md)).
- `OLLAMA_ANSWER_MODEL`: the model that writes the answer. Unset or empty:
  `hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M`. `OLLAMA_MODEL` then only rewrites the query.
  See [Model selection](#model-selection).
- `OLLAMA_THINK`: thinking mode; not sent to an OCC-RAG model.
- `OLLAMA_NUM_CTX`: context window sent to Ollama on every call, warmup included,
  so the model is not reloaded on the first query. It has to fit the retrieved chunks.

## Model selection

Ollama is the required default LLM provider. Two steps use a model:

| Step | Default model | Setting |
|---|---|---|
| Query rewrite | `qwen3:0.6b`, thinking off | `OLLAMA_MODEL` |
| Answer | `hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M` (OCC-RAG-0.6B) | `OLLAMA_ANSWER_MODEL` |

- Equal names mean one model does both steps.
- A model whose name contains `occ-rag` gets the [OCC format](api.md#answers-grounding-and-safety), with an output cap
  of 1536 tokens. Every other model gets a prompt that asks for `[n]` markers.
- A hosted Gemini provider is available opt-in behind `LLM_PROVIDER=gemini` and
  `GEMINI_API_KEY`. It then does both steps and `OLLAMA_ANSWER_MODEL` is ignored
  ([hosted provider, ADR-0016](adr/0016-optional-hosted-llm-provider.md)).

On the 65 golden questions the judge passed 29 OCC-RAG answers against 20 for
`qwen3:0.6b` (LLM-made labels and verdicts, not human-verified). OCC-RAG is about 2.6
times slower and clearly worse on multi-section questions, so the fixed decision rule
would have kept `qwen3:0.6b`. The owner chose to ship it
([answer model, ADR-0032](adr/0032-occ-answer-model.md), Proposed). In 5 timed questions on the
running app the median total was about 30 s and the slowest about 100 s, with no answer.
The rewrite choice: [default model, ADR-0015](adr/0015-default-model-qwen3-06b-no-thinking.md) and
the speed measurements in [`docs/benchmarks.md`](benchmarks.md).
