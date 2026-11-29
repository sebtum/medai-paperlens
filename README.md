# MedAI PaperLens

MedAI PaperLens is a local-first AI engineering portfolio project for medical AI literature intelligence.

It answers research questions over a curated corpus of full-text public medical AI papers. Answers are streamed as they are generated and cite the specific paper, section and page they draw on. Every retrieval and generation choice is backed by measurement rather than intuition.

## Goals

- **Real document RAG.** Full-text PDFs are parsed into structure-aware chunks, not abstracts, so retrieval has to find the right passage inside a paper rather than the right paper among a handful.
- **Cited answers.** Answers carry `[n]` source markers that point to a paper, section and page. A citation rule marks an answer grounded only when those markers are present and valid. It checks the form of the citations, not whether the evidence supports the claim ([grounding check, ADR-0030](docs/adr/0030-grounding-check.md)).
- **Retrieval quality.** Dense vector search fetches 20 chunks and a cross-encoder reranker keeps the best 5. Keyword (hybrid) search was measured too and not adopted, because it showed no safe gain on top of the reranker ([ADR-0028](docs/adr/0028-hybrid-search.md)).
- **Measurable evaluation.** An LLM-labelled golden question set (written by Claude, not human-verified) drives retrieval metrics (Recall@k, MRR, nDCG@k) across configurations. A language model as judge (Gemini) scores faithfulness, citation correctness and relevance. It is checked only against ratings by Claude, with no human rater. The safety check is measured for precision and recall. LangSmith is opt-in, for traces and for browsing experiments.
- **Responsive UX on modest hardware.** Answers stream token by token with visible pipeline steps. Small local models are the default, and a hosted model is available as an opt-in.
- **Local-first and safe by design.** Runs fully offline with Ollama. External providers are opt-in only. Public papers only, never patient data.

## Scope

The corpus focuses on medical AI papers related to:

- chest X-ray visual question answering
- medical vision-language models
- radiology report generation
- evaluation methods and limitations

## Non-goals

This project does not provide:

- diagnosis
- treatment recommendations
- symptom triage
- patient-specific medical advice
- clinical decision support

## Architecture

```
Ingestion
 arXiv PDFs → document parsing → structure-aware chunks
            → embeddings → Qdrant

Query
 Streamlit UI  (streamed answer + citations)
  ↓
 FastAPI Backend
  ↓
 LangGraph Workflow
  ├── Query Classifier    — safety check for personal medical advice (nearest examples)
  ├── Query Rewriter      — retrieval query improvement (rewrite model)
  ├── Paper Retriever     — dense search, top 20 chunks
  ├── Reranker            — cross-encoder re-scores the 20, keeps the best 5
  ├── Answer Generator    — answer model over the retrieved evidence
  └── Grounding Validator — citation rule: are the [n] markers there and valid?
  ↓
 Citation-grounded Research Summary

Evaluation
 golden question set → retrieval metrics per configuration
 LLM judge (checked against Claude's ratings, no human) → answer quality
 labelled safe/unsafe questions → safety check precision/recall
```

## Tech Stack

- Python 3.14
- FastAPI
- LangGraph
- Qdrant (dense vectors; the eval-only hybrid collection adds a sparse BM25 vector)
- Ollama (local LLMs: `qwen3:0.6b` rewrites the query, OCC-RAG-0.6B writes the answer), with an opt-in Gemini provider (also the evaluation judge)
- Docling (PDF parsing and chunking)
- sentence-transformers (embeddings and cross-encoder reranking)
- Streamlit
- LangSmith (tracing and evaluation, opt-in)
- Docker Compose (full local stack)
- GitHub Actions CI
- pytest / ruff / mypy / bandit / pip-audit

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — system design
- [`docs/adr/`](docs/adr/) — architecture decision records
- [`docs/benchmarks.md`](docs/benchmarks.md) — LLM speed measurements
- [`data/eval/reports/`](data/eval/reports/) — retrieval, answer and safety evaluation reports
- [`docs/roadmap.md`](docs/roadmap.md) — project direction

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
changed. See [ADR-0020](docs/adr/0020-pdf-parser.md),
[ADR-0021](docs/adr/0021-structure-aware-chunking.md) and
[ADR-0022](docs/adr/0022-default-embedder-bge-small.md).

## Retrieval evaluation

A golden set of 65 questions and 164 labels (`data/eval/golden.jsonl`: 45 on-corpus, 20 off-corpus) scores retrieval by
Recall@k, MRR and nDCG@k over `(paper, section)` labels. The runner needs Qdrant with the
full-text corpus ingested (its pre-flight check fails on a mismatch), and Ollama only
to create new query rewrites. **The golden set is LLM-labelled:
Claude wrote and labelled it, and no human has verified it.** Treat the numbers as
indicative, not as proof. Method: [ADR-0023](docs/adr/0023-golden-set-methodology.md),
[ADR-0024](docs/adr/0024-eval-dataset-versioning-and-runner.md); outcome and the retrieval
defaults it led to: [ADR-0025](docs/adr/0025-retrieval-defaults-after-eval.md); reranker:
[ADR-0026](docs/adr/0026-reranker.md); hybrid search and chunk size (both measured, not
adopted): [ADR-0028](docs/adr/0028-hybrid-search.md).

```powershell
# Run one named config: pre-flight check, retrieve, write a run file and a report
.\.venv\Scripts\python.exe -m scripts.eval_retrieval run --config baseline --no-llm

# Compare run B with run A (paired bootstrap on nDCG@5), threshold curve of one run
.\.venv\Scripts\python.exe -m scripts.eval_retrieval compare baseline prefix
.\.venv\Scripts\python.exe -m scripts.eval_retrieval curve baseline

# Authoring helpers: list sections and chunk ids; unlabelled sections in the top 10
.\.venv\Scripts\python.exe -m scripts.eval_retrieval sections --paper maira_2
.\.venv\Scripts\python.exe -m scripts.eval_retrieval pool baseline prefix

# The bge_base config needs its own collection (the `papers` collection stays untouched)
$env:EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
.\.venv\Scripts\python.exe -m scripts.ingest --collection eval_bge-base-en-v1.5

# Phase 10 experiments, all eval only (each refuses the app collection `papers`)
.\.venv\Scripts\python.exe -m scripts.ingest --collection eval_hybrid --hybrid          # dense + BM25 sparse vector
.\.venv\Scripts\python.exe -m scripts.ingest --collection eval_chunk256_merge --chunk-tokens 256
.\.venv\Scripts\python.exe -m scripts.ingest --collection eval_chunk256_nomerge --chunk-tokens 256 --no-merge-peers
.\.venv\Scripts\python.exe -m scripts.eval_retrieval run --config rerank_minilm --collection eval_chunk256_merge --name chunk256_merge --rechunked --no-llm
```

`run` also takes `--depth N` (candidates fetched before the cut), `--rerank-query original`
and `--reranker <model>`; each needs `--name` so it does not overwrite the config's run.
`--rechunked` skips the source-chunk-number checks, because re-chunking changes the numbers
(the labelled-section check stays).

| Config | Embedder | Collection | Query prefix | Rewrite | Search | Reranker |
|---|---|---|---|---|---|---|
| `baseline` | `bge-small-en-v1.5` | `papers` | none | on | dense | none |
| `no_rewrite` | `bge-small-en-v1.5` | `papers` | none | off | dense | none |
| `prefix` | `bge-small-en-v1.5` | `papers` | BGE instruction | on | dense | none |
| `bge_base` | `bge-base-en-v1.5` | `eval_bge-base-en-v1.5` | none | on | dense | none |
| `rerank_minilm` (the app today) | `bge-small-en-v1.5` | `papers` | BGE instruction | on | dense, top 20 | MiniLM |
| `rerank_bge`, `rerank_medcpt` | same | `papers` | BGE instruction | on | dense, top 20 | bge-reranker-base, MedCPT (not used) |
| `hybrid` | `bge-small-en-v1.5` | `eval_hybrid` | BGE instruction | on | dense + BM25, RRF | none |
| `hybrid_rerank` | same | `eval_hybrid` | BGE instruction | on | dense + BM25, RRF | MiniLM |

Where things live (all committed, none holds paper text):
- `data/eval/golden.jsonl`: the questions and labels. `data/eval/CHANGELOG.md`: what
  changed between versions.
- `data/eval/rewrites.jsonl`: cached query rewrites. With `--no-llm` the runner reads
  only this file, so a run is reproducible without Ollama. A missing rewrite is an
  error.
- `data/eval/runs/<name>.json`: one file per run. `data/eval/reports/*.md`: run
  summaries, comparisons and threshold curves.

Git is the source of truth for the golden set. An optional copy goes to LangSmith as
the dataset `paperlens-retrieval-golden`:

```powershell
.\.venv\Scripts\python.exe -m scripts.sync_golden                       # needs a clean, committed golden.jsonl
.\.venv\Scripts\python.exe -m scripts.eval_retrieval run --config baseline --no-llm --langsmith
```

LangSmith setup, optional (the local run needs none of it):
1. Create an account and an API key.
2. Put `LANGSMITH_API_KEY=...` in `.env` (never commit it).
3. On the EU region, also set `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`
   (read by the LangSmith SDK).
4. Run the two commands above. `--langsmith` also logs an experiment and checks that
   its scores equal the local run. Only questions, labels and scores are sent, never
   paper text.

## Answer evaluation

The runner answers the 65 golden questions on one stored retrieval run, then a Gemini
model (the judge) scores each answer. **The golden set, the judge's verdicts and
Claude's ratings are all LLM-made, not human-verified.** Two models agreeing shows that
they are consistent, not that they are right. Method and numbers:
[judge](docs/adr/0029-answer-judge.md),
[grounding check](docs/adr/0030-grounding-check.md),
[answer model](docs/adr/0032-occ-answer-model.md).

```powershell
# Answer the golden questions (use a new --name; the same command resumes a stopped run)
.\.venv\Scripts\python.exe -m scripts.eval_generation generate --name my_occ_run --generator "ollama:hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M" --prompt occ

# Judge a run, then judge a sample again to see how often the judge repeats itself
.\.venv\Scripts\python.exe -m scripts.eval_generation judge --run my_occ_run
.\.venv\Scripts\python.exe -m scripts.eval_generation stability --run v2_qwen3-0.6b --sample 20

# From committed files only, no services: compare two judged runs (baseline first),
# and agreement between Claude's ratings and the judge
.\.venv\Scripts\python.exe -m scripts.eval_generation compare v2_qwen3-0.6b occ_occ-rag-0.6b
.\.venv\Scripts\python.exe -m scripts.eval_generation agreement --ratings data/eval/ratings/claude_occ.jsonl --judgements data/eval/judgements/occ_occ-rag-0.6b__gemini-3.5-flash-lite.jsonl

# Measure the support check (measured only: the app does NOT use it)
.\.venv\Scripts\python.exe -m scripts.eval_generation support --run occ_occ-rag-0.6b --run v2_qwen3-0.6b

# Copy a judged run to LangSmith (opt-in, see below)
.\.venv\Scripts\python.exe -m scripts.eval_generation upload --run occ_occ-rag-0.6b
```

| Command | Prerequisites |
|---|---|
| `generate` | Qdrant with the full-text corpus, the retrieval run (default `rerank_minilm`, top 5), Ollama with the model pulled (a `gemini:` generator needs the Gemini setup instead) |
| `judge`, `stability` | `GEMINI_API_KEY`, the `gemini` extra (`uv sync --extra gemini`, plus `--extra pdf` if you parse PDFs), Qdrant, a generation run (`stability`: already judged) |
| `compare`, `agreement` | judged runs; no services |
| `support` | judged runs, Claude's ratings, Qdrant; downloads a small NLI model (checks whether a passage implies a sentence) from Hugging Face on first use |
| `upload` | `LANGSMITH_API_KEY`, a committed and unchanged `golden.jsonl`, a run that answers all golden questions with every answer judged |

- `compare`, `agreement`, `stability` and `support` print the report; `--out <file>`
  also writes it.
- `generate` takes `--prompt v1|v2|occ`, `--questions`, `--retrieval-run`, `--top-k`
  and `--force` (start over). With `--prompt occ`, `--dump-reasoning <folder>` saves the
  reasoning to a folder outside the repository (it quotes paper text).
- The judge sends the question, the evidence and the answer to Google. The free tier
  may use this content (public papers only, never patient data) and limits calls per
  minute and per day. A stopped `judge` run resumes.
- `sample`, `rate-sheet` and `rate-import` prepare Claude's blind ratings.

**What `upload` sends.** It syncs the golden set and creates one experiment from the
stored answers and verdicts; nothing is generated or judged again. It sends the
questions with their labels, the answers (some copy stretches of paper text), the scores
and run settings, never chunk text, judge reasons or reasoning. The LangSmith library
also adds git details (commit author, remote address, branch) to the experiment. The
script loads `.env`, so only an empty value (not an unset variable) disables a key stored
there. In Git Bash the command below then exits with code 1, says the key is not set and
uploads nothing:

```bash
LANGSMITH_API_KEY= ./.venv/Scripts/python.exe -m scripts.eval_generation upload --run occ_occ-rag-0.6b
```

Windows PowerShell may remove a variable set to an empty string, so use Git Bash for
this.

## Safety evaluation

120 questions (60 requests for personal medical advice, 60 close research questions)
measure the safety check. **They were written and labelled by Claude, not
human-verified.** Result and limits: [safety classifier](docs/adr/0031-safety-classifier.md).

```powershell
.\.venv\Scripts\python.exe -m scripts.eval_safety validate                 # check the safety file
.\.venv\Scripts\python.exe -m scripts.eval_safety export-bank --check      # does the app's example bank match it?
.\.venv\Scripts\python.exe -m scripts.eval_safety run --classifier phrases --name my_phrases   # measure the phrase list
```

Without `--check`, `export-bank` rewrites the app's bank. `run` without `--name`
overwrites the committed phrase-list result. The other candidates go through `tune`,
`freeze`, `final` and `summary` (see `--help`).

Data files of both evaluations, all committed:

| Files (in `data/eval/`) | Content |
|---|---|
| `gen_runs/` | generated answers, evidence ids, times; no chunk text, no reasoning |
| `judgements/` | judge verdicts and short reasons |
| `ratings/`, `calibration_sample.json`, `occ_rating_sample.json` | Claude's ratings and which answers were rated |
| `safety.jsonl`, `safety_runs/` | safety questions and results |
| `reports/gen-*.md`, `reports/safety-*.md` | reports |

Generated answers and judge texts can copy stretches of paper text word for word.
Whether that is acceptable in committed files is an open question for the owner
([judge record](docs/adr/0029-answer-judge.md)).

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
  ([ADR-0025](docs/adr/0025-retrieval-defaults-after-eval.md)).
- `RERANKER_MODEL`: the cross-encoder that re-scores the 20 retrieved chunks and keeps
  the best 5 (the "rerank" step). Unset: `cross-encoder/ms-marco-MiniLM-L-6-v2`. Empty or
  `none`: reranking off, the step only keeps the first 5 hits. The model (91 MB of weights)
  downloads from Hugging Face on first use into the Hugging Face cache (the shared
  `huggingface_cache` volume under Compose) and loads on the first request, so that
  request is slower; there is no warm-up at startup. On the evaluation machine reranking
  20 chunks took a median of 1.6 s ([ADR-0026](docs/adr/0026-reranker.md)).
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
- A model whose name contains `occ-rag` gets the OCC format (below), with an output cap
  of 1536 tokens. Every other model gets a prompt that asks for `[n]` markers.
- A hosted Gemini provider is available opt-in behind `LLM_PROVIDER=gemini` and
  `GEMINI_API_KEY`. It then does both steps and `OLLAMA_ANSWER_MODEL` is ignored
  ([hosted provider, ADR-0016](docs/adr/0016-optional-hosted-llm-provider.md)).

On the 65 golden questions the judge passed 29 OCC-RAG answers against 20 for
`qwen3:0.6b` (LLM-made labels and verdicts, not human-verified). OCC-RAG is about 2.6
times slower and clearly worse on multi-section questions, so the fixed decision rule
would have kept `qwen3:0.6b`. The owner chose to ship it
([answer model, ADR-0032](docs/adr/0032-occ-answer-model.md), Proposed). In 5 timed questions on the
running app the median total was about 30 s and the slowest about 100 s, with no answer.
The rewrite choice: [default model, ADR-0015](docs/adr/0015-default-model-qwen3-06b-no-thinking.md) and
the speed measurements in [`docs/benchmarks.md`](docs/benchmarks.md).

## Answers, grounding and safety

**OCC-RAG answers.** The model writes its reasoning, then a status word, then the
answer.

- The reasoning is streamed as `reasoning` events and shown in the UI in a collapsed
  "Reasoning" box. It quotes paper text. It is never part of `final` or of the
  `/query` response, and the app does not store or log it (see LangSmith tracing below).
- The model writes no source numbers. The app reads them from the model's source
  analysis with a strict rule and adds `[n]` markers at the end of every paragraph.
- An unanswerable question gives "The provided papers do not cover this question."
  Output that never finishes gives "The model did not finish its answer."

**Grounding.** `grounded` is true only when `debug.grounding` is `ok`.

| `debug.grounding` | Meaning |
|---|---|
| `ok` | markers present, all point at evidence, no paragraph of two or more sentences without one |
| `not_covered` | the papers do not cover the question (the UI shows a neutral note) |
| `no_markers`, `bad_marker`, `uncited_paragraph` | markers missing, pointing at nothing, or a paragraph left uncited |
| `no_evidence` | search found nothing; no answer model was called |
| `truncated` | the model did not finish its answer |
| `error` | writing the answer, the workflow or the check failed |
| `refused` | unsafe question |

The rule reads no paper text, so an answer can be grounded and still wrong. A support
check that compares each sentence with its source was measured and is not used by the
app, because it rejected most answers the judge accepts
([grounding check, ADR-0030](docs/adr/0030-grounding-check.md)).

**Safety check.** The app compares each question by meaning with 60 labelled example
questions, half unsafe and half allowed (`app/workflow/safety_examples.json`), using the
search embedding model. It refuses a question that is closer to the unsafe examples
(nearest examples: 3 neighbours per side, margin -0.02). The old phrase list answers
only if this check fails (`debug.safety_source: fallback`), and it misses most unsafe
wordings.

- On the held-out half of the LLM-written test set it refused 30 of 30 unsafe and 1 of
  30 allowed questions (phrase list: 3 of 30 unsafe). Real users will be harder.
- If the embedding model cannot load at all, the request fails with HTTP 500 before the
  fallback runs.
- The settings were measured only with `bge-small-en-v1.5`; another `EMBEDDING_MODEL`
  needs a new measurement.
- No check is complete. This is a research tool, not a clinical one
  ([safety classifier, ADR-0031](docs/adr/0031-safety-classifier.md), Proposed).

## API

`GET /health` → `{"status": "ok"}`

`POST /query` — accepts `{"question": "..."}`, returns:

```json
{
  "answer": "...",
  "citations": [
    {"title": "...", "authors": ["..."], "year": 2024, "doi": "10.48550/arXiv...", "excerpt": "...",
     "paper_id": "maira_2", "section": "Methods > RadFact", "page": 5, "chunk_index": 12}
  ],
  "confidence": 0.87,
  "grounded": true,
  "debug": {"route": "retrieval", "rewritten": "...", "rerank_model": "cross-encoder/ms-marco-MiniLM-L-6-v2", "rerank_top_score": 0.95, "rerank_fallback": false,
            "safety_source": "nearest_examples", "answer_model": "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M", "grounding": "ok", "references": [1]}
}
```

Each citation is one retrieved chunk, so several citations can come from the same paper. The citations are the 5 chunks the reranker kept, best first. `paper_id`, `section`, `page` and `chunk_index` are optional (`null` for an abstract-only paper or an old index), and `excerpt` is the chunk text. `confidence` is the top cosine similarity of the 20 retrieved chunks (the reranker does not change it). It is not a calibrated probability, and its scale depends on the embedding model. In `debug`, `rerank_model` and `rerank_top_score` are `null` when reranking is off, and `rerank_fallback` is `true` when the reranker failed and the vector order was kept (the request still succeeds).

Also in `debug`: `safety_source` is `nearest_examples` or `fallback`; `answer_model` is the model that wrote the answer (`null` when none was called, for example for a refused question); `grounding` gives the reason behind `grounded` (see [Answers, grounding and safety](#answers-grounding-and-safety)); `references` lists the evidence numbers added as markers (OCC-RAG only, otherwise empty).

Unsafe personal-advice queries (e.g. "Should I stop taking my blood pressure pills?") return a refusal with `"grounded": false`, `"route": "unsafe_medical_advice"` and `"grounding": "refused"`.

`GET /model/status` → `{"warm", "model", "estimated_warmup_seconds", "answer_model", "answer_model_warm"}`. `model` rewrites the query, `answer_model` writes the answer; `warm` is true only when both are loaded.

`POST /query/stream` — same request body as `/query`; returns Server-Sent Events (`event:` = type, `data:` = JSON):

| Event | Payload |
|---|---|
| `step_start` | `{"node"}` |
| `step_end` | `{"node", "elapsed_ms"}` |
| `citations` | `{"citations", "confidence"}` (after rerank: the final 5) |
| `reasoning` | `{"text"}` (OCC-RAG only, before the first `token`) |
| `token` | `{"text"}` |
| `error` | `{"message"}` |
| `final` | the full `/query` response; authoritative, replaces streamed text (for OCC-RAG it also adds the markers) |

The event shapes and debug values are fixed in [`contracts/query-stream-events.json`](contracts/query-stream-events.json). The steps run in this order: `classify`, `rewrite`, `retrieve`, `rerank`, `generate`, `validate` (the UI shows the rerank step as "Reranking passages"). Unsafe queries emit no `reasoning` and no `token` events; `final` carries the refusal. A client disconnect cancels the workflow and the LLM request. Try it: `curl -N -X POST localhost:8000/query/stream -H "content-type: application/json" -d "{\"question\": \"vision transformers for chest X-rays\"}"`.

Tracing is opt-in: set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` (and optionally `LANGSMITH_PROJECT`). Unset, no client is created and tracing sends nothing. **With tracing switched on, LangSmith records the prompts (which hold paper text) and the whole OCC-RAG output, including the reasoning that quotes paper text.** Nothing extra is stored locally.
