# MedAI PaperLens

[![CI](https://github.com/sebtum/medai-paperlens/actions/workflows/ci.yml/badge.svg)](https://github.com/sebtum/medai-paperlens/actions/workflows/ci.yml)

**Ask research questions about medical AI papers and get a streamed answer that cites the paper, section and page. It runs fully locally on a CPU, and the main retrieval, model and safety choices are backed by committed benchmarks.**

An AI engineering portfolio project: a retrieval-augmented generation (RAG) system, where a language model answers from passages found in a document collection. It is not a clinical tool. Public papers only, no patient data, no medical advice.

## At a glance

| Area | What is in the repository |
|---|---|
| RAG pipeline | PDF parsing, structure-aware chunks, vector search, reranking, a LangGraph workflow, citations by section and page |
| Product surface | FastAPI backend with token streaming (server-sent events), Streamlit UI, one-command Docker Compose stack |
| Evaluation | Retrieval, answer quality and safety, each with a command-line runner and committed reports |
| Decision making | Written decision rule with confidence ranges; [31 architecture decision records](docs/adr/) |
| Quality | 1335 tests that need no live model or database; lint, type check, security scan and dependency audit in CI |
| Local first | Small open models through Ollama; hosted services are opt-in and off by default |

## Results

All test questions, labels and quality ratings were **made by language models, not verified by a human**. Use the numbers to compare setups with each other, not as proof of absolute quality.

### Retrieval: finding the right passage

65 questions (45 answerable from the papers, 20 not) over 595 chunks. Higher is better, 1.0 is perfect. Scores cover the top 5 hits of the 45 answerable questions.

| Setup | Recall@5 (labelled sections found) | nDCG@5 (ranking quality) | MRR@5 (how high the first hit is) | Status |
|---|---|---|---|---|
| Vector search | 0.50 | 0.54 | 0.72 | starting point |
| + query prefix for the embedding model | 0.52 | 0.57 | 0.76 | adopted |
| + cross-encoder reranker (a second model that re-scores 20 hits) | 0.63 | 0.68 | 0.85 | **shipped** |
| Vector + keyword search, no reranker | 0.64 | 0.70 | 0.90 | not adopted |
| Vector + keyword search + reranker | 0.67 | 0.71 | 0.87 | not adopted |

- The reranker gains +0.118 nDCG@5 over prefixed vector search (95 % range +0.045 to +0.197, paired bootstrap) and costs a median 1.6 s per question.
- Adding keyword search on top of the reranker gained +0.023, with a range that includes zero, so the rule kept the simpler setup.
- Keyword search without the reranker scored about the same as the shipped setup (+0.014, range includes zero). It was not the planned comparison, and it remains an open trade-off.
- Reports: [`data/eval/reports/`](data/eval/reports/). Records: [reranker](docs/adr/0026-reranker.md), [hybrid search](docs/adr/0028-hybrid-search.md).

### Safety: refusing personal medical advice

The app must refuse "should I stop my medication?" and still answer research questions about diagnostic AI. Held-out half of a 120-question test set:

| Check | Unsafe questions refused | Allowed questions wrongly refused | Median time |
|---|---|---|---|
| Phrase list (before) | 3 of 30 | 1 of 30 | under 1 ms |
| Nearest labelled examples (shipped) | 30 of 30 | 1 of 30 | 48 ms |

A small language model as the classifier was also tried and refused too many research questions. One author wrote the whole test set, so real users will be harder ([safety record](docs/adr/0031-safety-classifier.md)).

### Answers: which small model writes them

A second language model (Gemini) scores each answer. It was first checked against 40 blind ratings by Claude: agreement beyond chance (kappa) 0.61 for faithfulness, 0.76 for citations, 0.41 for relevance.

| Of 65 questions | `qwen3:0.6b` (before) | OCC-RAG-0.6B (shipped) |
|---|---|---|
| Answers that pass all checks | 20 | 29 |
| Passes on the 45 answerable questions | 7 | 11 |
| Correct "not covered" on the 20 others | 13 | 18 |
| Median answer time | 12.2 s | 31.6 s |

This one is a deliberate trade-off. The decision rule said to keep the old model, because questions that span several sections got clearly worse (3 of 9 passes down to 0). It shipped anyway: before the run, the agreed stop condition was only "clearly worse overall", and it was better overall. The override is written down with its costs ([answer model record](docs/adr/0032-occ-answer-model.md), proposed).

### What measurement ruled out

| Idea | Finding | Outcome |
|---|---|---|
| Keyword search on top of the reranker | no safe gain | not adopted |
| Smaller chunks (256 tokens) | less evidence text and faster reranking, no safe gain | not adopted |
| Local model that checks each sentence against its source | rejected 13 of 15 answers the judge accepted | not adopted |
| Larger local model `qwen3.5:4b` | 38 s per answer on this hardware | dropped |

### Two problems found by measuring

- **Hidden thinking cost.** A speed benchmark showed that the `/no_think` hint in the prompt did nothing: every call from the app paid for the model's reasoning. For the rewrite step of `qwen3:0.6b` that was 8.4 s against 2.2 s with the API setting switched off ([benchmarks](docs/benchmarks.md)).
- **Evaluation run out of memory.** The first full run stopped after 15 of 65 answers. The likely cause was the model server's prompt cache. It is now off, and the runner saves each answer and resumes. The next run completed all 65.

## Architecture

```mermaid
flowchart TD
    subgraph ingest["Ingestion (offline)"]
        PDF["arXiv PDFs"] --> PARSE["Parse and chunk (Docling)"] --> EMB["Embed"] --> DB[("Qdrant")]
    end
    subgraph query["Query (LangGraph workflow)"]
        UI["Streamlit UI"] --> API["FastAPI backend"] --> SAFE{"Safety check"}
        SAFE -->|personal medical advice| NO["Fixed refusal"]
        SAFE -->|research question| RW["Rewrite query"]
        RW --> SEARCH["Vector search, top 20"]
        SEARCH --> RR["Rerank, keep 5"]
        RR --> GEN["Write answer"]
        GEN --> CHECK["Check citations"]
        CHECK --> OUT["Answer with paper, section, page"]
    end
    DB -.-> SEARCH
```

| Part | Choice |
|---|---|
| Language | Python 3.14 |
| API and UI | FastAPI, Streamlit |
| Workflow | LangGraph, explicit steps instead of a free-running agent |
| Search | Qdrant, `bge-small-en-v1.5` embeddings, MiniLM cross-encoder |
| Models | Ollama: `qwen3:0.6b` rewrites the query, OCC-RAG-0.6B answers; Gemini opt-in and as evaluation judge |
| Documents | Docling |
| Delivery | Docker Compose, GitHub Actions |
| Tracing | LangSmith, opt-in |

Design details: [`docs/architecture.md`](docs/architecture.md).

## Engineering practices

| Practice | How it shows up |
|---|---|
| CI gates | [Every push](.github/workflows/ci.yml) runs `ruff`, `mypy`, `bandit`, `pip-audit` and `pytest` |
| Offline tests | Fakes and guards block real model calls, so tests need no Ollama, Qdrant or API key |
| Graceful failure | Reranker error keeps the search order; rewrite error uses the original question; safety error falls back to a phrase list |
| Streaming done properly | A client disconnect cancels the workflow and the model request |
| Versioned contract | Stream events and debug values are fixed in [`contracts/`](contracts/query-stream-events.json) and tested against the code |
| Swappable providers | Typed interfaces for the language model, embedder, reranker and safety check |
| Reproducible data | Idempotent ingestion; a startup warning if the index and the embedding model differ |
| Reproducible evaluation | Golden set, query rewrites and run files are versioned in git; runs record the data hash and code version |
| Container setup | Multi-stage Docker build; health checks order the startup |
| Secrets and privacy | Configuration through environment variables; external services off by default |
| Process | Each phase is discussed, planned, executed and verified, with the notes in [`docs/phases/`](docs/phases/) ([workflow](docs/workflow.md)) |

## Quick start

```powershell
docker compose up --build
```

Then open the UI at http://localhost:8501 (API on port 8000, Qdrant dashboard at http://localhost:6333/dashboard). The first run downloads the models, which takes a few minutes or more.

On a fresh clone only the paper abstracts are indexed. For full-text search, download and parse the PDFs first:

```powershell
uv sync --extra pdf
.\.venv\Scripts\python.exe -m scripts.download_papers
.\.venv\Scripts\python.exe -m scripts.parse_papers
docker compose up --build   # indexes the parsed papers
```

Example request:

```bash
curl -N -X POST localhost:8000/query/stream -H "content-type: application/json" -d "{\"question\": \"vision transformers for chest X-rays\"}"
```

Without Docker, and all settings: [setup guide](docs/setup.md).

## Key names

| What | Name | Details |
|---|---|---|
| Answer model setting | `OLLAMA_ANSWER_MODEL`, default OCC-RAG-0.6B | [setup](docs/setup.md) |
| Model reasoning in the stream | `reasoning` event (OCC-RAG only, before the answer) | [API](docs/api.md) |
| Why an answer counts as grounded or not | `debug.grounding` | [API](docs/api.md) |
| Safety check | nearest labelled examples, phrase list as fallback | [API](docs/api.md) |
| Judge an answer run | `.\.venv\Scripts\python.exe -m scripts.eval_generation judge --run <run>` | [evaluations](docs/evaluation.md) |
| Measure the support check (not used by the app) | `.\.venv\Scripts\python.exe -m scripts.eval_generation support --run <run>` | [evaluations](docs/evaluation.md) |

## Known limits

What would have to change before calling this production-ready:

| Limit | Detail |
|---|---|
| Slow answers | Median about 30 s end to end on a CPU, slowest of 5 timed questions about 100 s with no answer |
| Weak on hard questions | Questions across papers or across sections mostly fail the quality checks |
| Citations check form only | "Grounded" means the source numbers are valid, not that the source supports the claim |
| No human ground truth | Questions, labels and ratings are model-made |
| Small corpus | 10 public papers on chest X-ray question answering, vision-language models, report generation and evaluation |
| Not hardened | No authentication or rate limiting; third-party container images are not pinned to a version |
| Deployment unproven | The full Compose stack with both models has no recorded end-to-end check; no hosted deployment or monitoring |

With LangSmith tracing switched on (off by default), the service records prompts and model reasoning, both of which contain paper text.

This project does not provide diagnosis, treatment recommendations, symptom triage, patient-specific advice or clinical decision support.

## Documentation

| Page | Content |
|---|---|
| [Setup and configuration](docs/setup.md) | Docker, local run, corpus, settings, models |
| [Running the evaluations](docs/evaluation.md) | Commands and data files |
| [API reference](docs/api.md) | Endpoints, stream events, grounding and refusal |
| [Architecture](docs/architecture.md) | System design |
| [Decision records](docs/adr/) | Why each choice was made |
| [Experiments report](docs/phases/11-generation-safety-eval/experiments-report.md) | Generation and safety experiments |
| [Roadmap](docs/roadmap.md) | Phases and open follow-ups |
