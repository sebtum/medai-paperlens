# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**IMPORTANT (Windows):** Do NOT use `uv run` to invoke tools. On Windows, `uv run` triggers a venv sync on every call and can corrupt the venv with "Access is denied" errors when removing dist-info files. Always invoke tools directly via the venv:

```powershell
# Run the API server
.\.venv\Scripts\uvicorn.exe app.main:app --reload

# Lint
.\.venv\Scripts\ruff.exe check .

# Format
.\.venv\Scripts\ruff.exe format .

# Type check
.\.venv\Scripts\mypy.exe app/

# Security scan (matches CI gate)
.\.venv\Scripts\bandit.exe -r app/

# Dependency CVE audit
.\.venv\Scripts\pip-audit.exe

# Full-text corpus, host side (Phase 8): download PDFs -> parse with Docling -> data/parsed/
.\.venv\Scripts\python.exe -m scripts.download_papers   # data/pdfs/<paper_id>.pdf (gitignored); --force re-downloads
.\.venv\Scripts\python.exe -m scripts.parse_papers      # needs the `pdf` extra (docling); --only <id>, --force

# Ingest papers into Qdrant (requires Qdrant running; no parsed cache = abstract-only fallback)
.\.venv\Scripts\python.exe -m scripts.ingest   # run as a module so `app` imports
.\.venv\Scripts\python.exe -m scripts.ingest --overwrite   # drop and re-index

# Ingest into another collection (eval only, e.g. a second embedder; `papers` stays untouched)
.\.venv\Scripts\python.exe -m scripts.ingest --collection eval_bge-base-en-v1.5
.\.venv\Scripts\python.exe -m scripts.ingest --collection eval_hybrid --hybrid                # eval only: dense + BM25 sparse vector (ADR-0028)
.\.venv\Scripts\python.exe -m scripts.ingest --collection eval_chunk256_merge --chunk-tokens 256 [--no-merge-peers]   # eval only: re-chunk (Phase 10, T11)

# Retrieval eval (Phases 9-10; run as modules, needs Qdrant; golden set is LLM-labelled, not human-verified)
.\.venv\Scripts\python.exe -m scripts.eval_retrieval run --config baseline --no-llm   # baseline | no_rewrite | prefix | bge_base | rerank_minilm | rerank_bge | rerank_medcpt | hybrid | hybrid_rerank; --langsmith also logs an experiment
.\.venv\Scripts\python.exe -m scripts.eval_retrieval run --config rerank_minilm --name rerank_minilm_d40 --depth 40 --no-llm   # --depth, --rerank-query, --reranker, --collection change a config and need --name; --rechunked for re-cut collections
.\.venv\Scripts\python.exe -m scripts.eval_retrieval compare baseline prefix          # paired bootstrap on nDCG@5
.\.venv\Scripts\python.exe -m scripts.eval_retrieval curve baseline                   # threshold curve
.\.venv\Scripts\python.exe -m scripts.eval_retrieval sections --paper maira_2         # authoring: sections and chunk ids
.\.venv\Scripts\python.exe -m scripts.eval_retrieval pool baseline prefix             # authoring: unlabelled sections in the top 10
.\.venv\Scripts\python.exe -m scripts.sync_golden                                     # copy golden.jsonl to LangSmith (opt-in, needs a clean committed file)

# Benchmark candidate LLM providers/models for speed (run as a module)
.\.venv\Scripts\python.exe -m scripts.benchmark_llm --models ollama:qwen3:0.6b,ollama:qwen3:1.7b

# Generation eval (Phase 11; run as modules; golden set, judge check and ratings are LLM-made, not human-verified)
.\.venv\Scripts\python.exe -m scripts.eval_generation generate --name <run> --generator "ollama:hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M" --prompt occ   # needs Qdrant + Ollama; --prompt v1|v2|occ, --retrieval-run, --top-k, --questions; same command resumes, --force starts over; --dump-reasoning <dir outside repo>
.\.venv\Scripts\python.exe -m scripts.eval_generation judge --run <run>               # Gemini judge: GEMINI_API_KEY + `gemini` extra + Qdrant; resumes
.\.venv\Scripts\python.exe -m scripts.eval_generation compare v2_qwen3-0.6b occ_occ-rag-0.6b   # baseline first; no services; --out <file>
.\.venv\Scripts\python.exe -m scripts.eval_generation agreement --ratings data/eval/ratings/claude_occ.jsonl --judgements data/eval/judgements/occ_occ-rag-0.6b__gemini-3.5-flash-lite.jsonl   # kappa, no services
.\.venv\Scripts\python.exe -m scripts.eval_generation stability --run <run> --sample 20       # judge a sample again (Gemini + Qdrant)
.\.venv\Scripts\python.exe -m scripts.eval_generation support --run <run>             # measure the NLI support check (Qdrant, local model); the app does not use it
.\.venv\Scripts\python.exe -m scripts.eval_generation upload --run <run>              # opt-in LangSmith: needs LANGSMITH_API_KEY + committed golden.jsonl; .env is loaded, so only an empty value (not unset) disables a stored key
# also: sample | rate-sheet | rate-import (Claude's blind ratings; the sheet goes to a folder outside the repo)

# Safety eval (120 questions written and labelled by Claude, not human-verified)
.\.venv\Scripts\python.exe -m scripts.eval_safety export-bank --check   # app/workflow/safety_examples.json equals the tune half; without --check it rewrites the bank
.\.venv\Scripts\python.exe -m scripts.eval_safety validate              # also: run --classifier phrases --name <n> | tune/freeze/final --candidate nearest|llm|cascade | summary

# Run the Streamlit UI
.\.venv\Scripts\streamlit.exe run ui/app.py

# Run all tests
.\.venv\Scripts\pytest.exe tests/

# Run a single test file
.\.venv\Scripts\pytest.exe tests/test_query.py

# Run a single test by name
.\.venv\Scripts\pytest.exe tests/test_query.py::test_query_unsafe_personal_advice_returns_refusal
```

If the venv ever appears broken (ImportError, package at "unknown location"), fix it with pip `--ignore-installed --no-deps` rather than `uv run`:

```powershell
.\.venv\Scripts\pip.exe install --ignore-installed --no-deps "<package>==<version>"
```

## Architecture

MedAI PaperLens is a local-first AI engineering project for medical AI literature intelligence — not a clinical tool. It accepts research questions and returns citation-grounded summaries over a constrained corpus of public medical AI papers.

### Request flow

```
Streamlit UI → FastAPI Backend → LangGraph Workflow
                                             ├── classify_node   (safety check: nearest examples, phrase list as fallback)
                                             ├── rewrite_node    (query rewriter, OLLAMA_MODEL)
                                             ├── retrieve_node   (Qdrant vector search, top 20)
                                             ├── rerank_node     (cross-encoder re-scores the 20, keeps the best 5)
                                             ├── generate_node   (answer model, OLLAMA_ANSWER_MODEL: OCC-RAG by default)
                                             └── validate_node   (citation-rule grounding check)
                                           → Citation-grounded response
```

### Current implementation (through Phase 11)

**API layer**
- `app/main.py` — FastAPI app factory; the lifespan builds `app.state.llm` (rewrite) and `app.state.answer_llm` (answer; the same object when the model names are equal), opens and warms each once; mounts `health_router`, `model_router`, and `query_router`; registers `UnsafeQueryError` exception handler.
- `app/api/routes/health.py` — `GET /health` endpoint.
- `app/api/routes/model.py` — `GET /model/status`: `warm` (both models), `model`, `estimated_warmup_seconds`, `answer_model`, `answer_model_warm`.
- `app/api/routes/query.py` — `POST /query` (builds and `ainvoke`s the LangGraph workflow, returns `QueryResponse`) and `POST /query/stream` (SSE via `EventSourceResponse`; `astream(["tasks","custom","values"])` run in its own task so a client disconnect cancels the graph and LLM; ADR-0017). Builds the `debug` keys.
- `app/core/exceptions.py` — `UnsafeQueryError`.
- `app/models/query.py` — `QueryRequest`, `Citation` (one per chunk; optional `paper_id`, `section`, `page`, `chunk_index`), `QueryResponse`, SSE event payloads (`StepStartEvent`, `StepEndEvent`, `CitationsEvent`, `ReasoningEvent`, `TokenEvent`, `ErrorEvent`).
- `contracts/query-stream-events.json` — events, fields, debug keys and values; `tests/test_stream_contract.py` checks the code against it.
- `ui/app.py` — Streamlit client: collapsed "Reasoning" box (plain text only: untrusted model output that quotes paper text), neutral note for a `not_covered` answer.

**LLM layer** (two clients: rewrite and answer)
- `app/llm/base.py` — `LlmProvider` Protocol with `generate()`, `stream()` and `generate_structured()` (ADR-0018); `ModelStatusProvider` Protocol with `model`, `warmup()`, `is_model_warm()`.
- `app/llm/ollama.py` — `OllamaClient`: async context manager; `generate()` and `stream()` (NDJSON, never yields `thinking`) call `/api/generate` (string prompt) or `/api/chat` (message list); `OLLAMA_NUM_CTX` (default 8192) is sent as `options.num_ctx` on every call including warmup. `make_ollama_client(model=None)`: default `OLLAMA_MODEL` (`qwen3:0.6b`); an OCC-RAG model gets `num_predict` 1536 and no `think` field, every other model gets `OLLAMA_THINK` (off by default).
- `app/llm/gemini.py` — `GeminiClient`: opt-in application provider over the `google-genai` SDK (optional extra); satisfies `LlmProvider` (incl. `stream()`) and `ModelStatusProvider` structurally; also the eval's judge. `generate`/`stream` on both clients are `@traceable` — LangSmith tracing is opt-in via `LANGSMITH_TRACING=true`, a no-op otherwise (ADR-0019). When on, the whole OCC output, including reasoning that quotes paper text, is recorded by LangSmith.
- `app/llm/factory.py` — `make_llm_provider()` dispatches on `LLM_PROVIDER` (`ollama` default, `gemini` opt-in); `make_answer_llm_provider(llm)` uses `OLLAMA_ANSWER_MODEL` (unset or empty: `hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M`), returns `llm` itself for equal names and for Gemini; `get_llm_provider()` / `get_answer_llm_provider()` are the FastAPI dependencies.

**Workflow layer** (LangGraph)
- `app/workflow/state.py` — `WorkflowState` TypedDict: `question`, `rewritten`, `is_unsafe`, `citations`, `confidence`, `answer`, `grounded`, `route`, `score_threshold`, `rerank_top_score`, `rerank_fallback`, `safety_source`, `grounding`, `answer_model`, `evidence_count`, `references`.
- `app/workflow/graph.py` — `build_workflow(client, provider, llm, reranker, safety=None, *, answer_llm=None)`: compiles the StateGraph; routes unsafe queries directly to END, safe queries through rewrite → retrieve → rerank → generate → validate. No `safety` = phrase list; no `answer_llm` = `llm` answers too.
- `app/workflow/classify.py` — `make_classify_node(classifier)`: sets `is_unsafe` / `route` / `safety_source`; a refusal sets the fixed answer and `grounding: refused`; a classifier error falls back to the phrase list. `classify_node` is the phrase list alone.
- `app/workflow/safety.py` — `SafetyClassifier` Protocol; the app ships `NearestExampleClassifier` (k=3, margin -0.02, bank `safety_examples.json`: 60 LLM-written questions; the retrieval embedder without query prefix); `get_safety_classifier()` dependency. The phrase list is the fallback; the LLM and cascade classifiers are eval only (ADR-0031). Known limit: if the embedding model cannot load, the request fails (HTTP 500) before the fallback.
- `app/workflow/rewrite.py` — `make_rewrite_node(llm)`: Ollama-backed query rewriter; falls back to original question on LLM error.
- `app/workflow/retrieve.py` — `make_retrieve_node(client, provider)`: embeds rewritten query, runs Qdrant search for `RETRIEVE_DEPTH` (20) hits, populates `citations` and `confidence` (cosine, not changed by the reranker).
- `app/workflow/rerank.py` — `make_rerank_node(reranker, *, keep=5)`: re-scores the 20 hits against the rewritten query (the original if the rewrite is empty) and keeps the best 5; `reranker=None` (off) just cuts to 5; a reranker error keeps the vector order, sets `rerank_fallback`, and the request still succeeds. Sets `rerank_top_score`; SSE `citations` is sent when this step ends (ADR-0026).
- `app/workflow/generate.py` — `make_generate_node(llm, *, evidence_budget_tokens=4000)`: synthesises answer from evidence (`[n] title — section (p. page)` + excerpt; a chars/3 budget guard drops whole lowest-ranked items, never truncates) via `llm.stream()` (always streams; events go to the LangGraph stream writer, a no-op under `ainvoke`); on LLM failure emits an `error` event and returns an error message. The format follows the model name: OCC-RAG (`occ_format`) sends `reasoning` then `token` events; every other model gets prompt "v2" (asks for `[n]` markers and a fixed "not covered" sentence). OCC reasoning never goes into the state, `final`, logs or committed files.
- `app/workflow/occ_format.py` — shared by app and eval: OCC prompt, output parser (answer = text after the last `ANSWERABLE`/`UNANSWERABLE`; none = truncated), strict reference rule (version `strict-1`) that adds `[n]` markers at paragraph ends, `OccStreamSplitter`, `is_occ_model()` (name contains `occ-rag`) (ADR-0032).
- `app/workflow/grounding.py` — `check_citations()` (pure citation rule, reads no paper text) and `SupportChecker` (NLI; eval only, not used by the app) (ADR-0030).
- `app/workflow/validate.py` — `validate_node`: keeps a `grounding` already set (`no_evidence`, `truncated`, `error`), else runs the citation rule; `grounded` is true only when `grounding` is `ok`.

**Retrieval layer**
- `app/retrieval/client.py` — `get_async_client()`: FastAPI dependency for `AsyncQdrantClient`, reads `QDRANT_URL` from env.
- `app/retrieval/embedding.py` — `EmbeddingProvider` Protocol; `get_embedding_provider()` FastAPI dependency; `SentenceTransformer` singleton; `get_model_name()` reads `EMBEDDING_MODEL` (default `BAAI/bge-small-en-v1.5`, ADR-0022; vector size comes from the model, no `VECTOR_DIM`); `SentenceTransformerProvider(model, query_prefix="")` prepends `query_prefix` in `embed()` (queries only, documents are never prefixed); `get_query_prefix()` reads `EMBEDDING_QUERY_PREFIX` (unset: BGE instruction for `BAAI/bge-*`, none otherwise; empty string = off; ADR-0025); `embed_async()` offloads to threadpool.
- `app/retrieval/parsed.py` — `load_parsed(parsed_dir, paper_id)`: loads the cached Docling JSON (`DoclingDocument`) from `data/parsed/`; `None` + warning if missing/invalid/path-traversal.
- `app/retrieval/chunking.py` — `chunk_paper(...)`: Docling `HybridChunker` over the parsed document plus the custom parts of ADR-0021 (heading levels, dropped sections, `Section > Subsection` label, token budget, manifest abstract = chunk 0); returns frozen `Chunk`s. No parsed file → abstract-only. Optional `max_tokens` and `merge_peers` exist for the eval-only chunk-size experiment (ADR-0028 addendum); the app uses the defaults.
- `app/retrieval/rerank.py` — `Reranker` Protocol (`model_name`, `score(query, passages)`, scores 0..1 by sigmoid); `CrossEncoderReranker` (sentence-transformers, loaded on first use, no warm-up); `get_reranker()` FastAPI dependency reading `RERANKER_MODEL` (unset: `cross-encoder/ms-marco-MiniLM-L-6-v2`; empty or `none`: off); a load error (`OSError`, `ValueError`) gives an `UnavailableReranker` that is remembered for 60 s, one request loads at a time, others get the stand-in at once; `reset_reranker_cache()` is for tests; `rerank_passage(title, section, text)` builds the text the model reads (ADR-0026).
- `app/retrieval/ingestion.py` — `ingest(papers_dir, client, model, *, model_name, parsed_dir=None, overwrite=False, tokenizer=None, ...)`: chunks every manifest, embeds in batches, point ID = `uuid5(paper_id:chunk_index)`, deletes a paper's points by `paper_id` filter then upserts into collection `papers`; recreates the collection when vector size or `embedding_model` differs. Eval-only options `hybrid=True` (named dense vector plus a Qdrant-computed BM25 sparse vector) and `chunk_max_tokens` / `merge_peers` refuse the app collection `papers`.
- `app/retrieval/consistency.py` — `embedding_model_mismatch()`: startup check that logs a warning when the collection's `embedding_model` differs from `EMBEDDING_MODEL` (never fails startup).
- `app/retrieval/search.py` — `search(vector, client, top_k, score_threshold, *, collection_name=...)`: queries Qdrant (`DEFAULT_SCORE_THRESHOLD` = 0.6, measured inert in Phase 9 and kept, ADR-0025), parses payloads defensively (malformed optional fields become `None`), returns `(list[Citation], float)`. `search_hits(...)` returns scored `RankedHit`s (with `chunk_type`) for the eval; `search_hits_hybrid(...)` (eval only, ADR-0028) fuses a dense and a BM25 prefetch by RRF.
- `scripts/download_papers.py` — downloads the arXiv PDFs named in the manifests to `data/pdfs/` (gitignored); skips existing files, rate-limited.
- `scripts/parse_papers.py` — host-only: Docling converts PDFs to `data/parsed/<paper_id>.json` (gitignored; Compose mounts it read-only). `docling` is in the optional `pdf` extra, never in the image; `docling-core[chunking]` is a main dependency.
- `scripts/ingest.py` — CLI ingestion script; `--papers-dir` / `PAPERS_DIR`, `--parsed-dir` / `PARSED_DIR`; `--collection` (default `papers`, the app collection; eval embedders use `eval_<model-slug>`); `--overwrite` flag; loads `.env`; `sys.exit(1)` on failure.

**Evaluation layer: retrieval** (Phases 9-10; ADR-0023, ADR-0024, ADR-0025, ADR-0026, ADR-0028)
- `app/evaluation/metrics.py` — pure `RankedHit`, `cut`, `collapse_sections`, `recall_at_k`, `mrr_at_k`, `ndcg_at_k`, `precision_at_k` and `recall_ceiling_at_k` (reported, not in the decision rule), crowding and table-hit helpers over `(paper_id, section)` labels.
- `app/evaluation/golden.py` — `GoldenEntry` / `Label` / `QuestionType`, `QUOTAS`, `load_golden`, `golden_sha256`, `validate_golden` (the golden-set rules).
- `app/evaluation/target.py` — `RetrievalConfig`, `retrieve_ranked` (top 20 at threshold 0, one retrieval per run), the committed rewrite cache (a rewrite fallback is a run failure), `preflight` (stale-label and embedding-model check against Qdrant).
- `app/evaluation/compare.py` — run records (`save_run` / `load_run`; each run records its `score_kind`: `cosine`, `rerank` or `rrf`, and only cosine runs are cut at the 0.6 threshold), stratified paired bootstrap, `verdict()` (the decision rule), per-type means and win/loss/tie counts, and the refusal gate curve (`gate_curve`).
- `app/evaluation/report.py` — markdown renderers for run summaries, comparisons and threshold curves; every header states the golden set is LLM-labelled, not human-verified.
- `app/evaluation/runner.py` — the `run`, `compare`, `curve` logic and `NAMED_CONFIGS` (`baseline`, `no_rewrite`, `prefix`, `bge_base`, `rerank_minilm`, `rerank_bge`, `rerank_medcpt`, `hybrid`, `hybrid_rerank`; options `--depth`, `--rerank-query`, `--reranker`, `--collection`, `--rechunked`); the eval embedder is built with an empty provider prefix so a config's prefix is added exactly once.
- `app/evaluation/authoring.py` — `sections` and `pool` helpers for writing and adjudicating the golden set.
- `app/evaluation/langsmith_sync.py` / `langsmith_eval.py` — dataset sync (git is the source of truth; hash stored on each example) and `aevaluate` adapters over the same metric functions.
- `scripts/eval_retrieval.py` — thin CLI: `run | compare | curve | sections | pool`; loads `.env`; exit 1 on failure.
- `scripts/sync_golden.py` — thin CLI: syncs `golden.jsonl` to the LangSmith dataset `paperlens-retrieval-golden`; refuses a dirty or invalid file.
- `data/eval/` — `golden.jsonl` (65 questions: 45 on-corpus, 20 off-corpus; 164 labels; **LLM-labelled by Claude, not human-verified**), `rewrites.jsonl` (rewrite cache), `adjudicated.jsonl` (sections read and rejected as labels, with a reason), `runs/*.json`, `reports/*.md`, `CHANGELOG.md`. No paper text in these. LF line endings are pinned in `.gitattributes` so the golden hash is stable.

**Evaluation layer: answers and safety** (Phase 11; ADR-0029 to ADR-0032, Proposed)
- `app/evaluation/generation.py` — generation runs over stored retrieval; frozen prompts `v1` / `v2` and the OCC layout; saves each answer to `<name>.partial.json` and resumes; run files hold evidence ids, no chunk text, no reasoning.
- `app/evaluation/judge.py` — Gemini judge (`gemini-3.5-flash-lite`, one hashed rubric), resumable verdict files, "answer passes", comparison, agreement, stability.
- `app/evaluation/agreement.py` — Cohen's kappa and Claude's blind-rating files; `gen_report.py` — markdown reports; `support_eval.py` — support check measurement.
- `app/evaluation/safety_eval.py` — safety set, split, classifier measurement, bank export and check.
- `langsmith_eval.py` also uploads a judged run (stored answers and verdicts only).
- `scripts/eval_generation.py`, `scripts/eval_safety.py` — thin CLIs.
- `data/eval/` — `gen_runs/`, `judgements/`, `ratings/`, `calibration_sample.json`, `occ_rating_sample.json`, `safety.jsonl`, `safety_runs/`, `reports/gen-*.md` / `safety-*.md`. Safety set, ratings and judge check are LLM-made, not human-verified. Never commit chunk text or reasoning. Generated answers and judge texts can copy stretches of paper text (open owner question, ADR-0029).

- `data/papers/*.json` — 10 curated public medical-AI papers: manifests with metadata, abstract, versioned `arxiv_id` and `pdf_url` (corpus). Full text comes from the PDFs via the parsed cache.

### Key architectural decisions

- **Constrained agentic RAG, not a full autonomous agent** — explicit workflow nodes, no open-ended multi-step web research (ADR-0001).
- **FastAPI backend, Streamlit UI** — UI holds no business logic; backend owns the RAG workflow (ADR-0004, ADR-0006).
- **Qdrant** for vector search over the paper corpus (ADR-0005).
- **Ollama** is the default and only required LLM provider. External providers must be opt-in and disabled by default (ADR-0007). Gemini is available as one such opt-in provider behind `LLM_PROVIDER=gemini` (ADR-0016).
- **LangGraph** is the workflow orchestrator (ADR-0008).
- **Docker Compose** before Kubernetes — do not add K8s until Compose is working (ADR-0002).
- **Two model roles** — `qwen3:0.6b` rewrites the query (ADR-0015), OCC-RAG-0.6B writes the answer (ADR-0032).
- **Grounded = citation rule**, not a support check (ADR-0030). **Safety = nearest examples** with the phrase list as fallback (ADR-0031). **Judge = Gemini**, eval only, checked only against Claude (ADR-0029). ADR-0029 to ADR-0032 are Proposed.
- **Running Ollama:** a host Ollama needs the answer model pulled (else `/model/status` stays cold and the UI blocks the chat). Separately, set the OS variable `LLAMA_ARG_CACHE_RAM=0` to keep its memory flat (Compose sets it by default). The Compose start script pulls both models and stops if a download fails.

### Build order constraint

Do not add the next layer until the current one is stable:
1. ~~FastAPI with `/health` and `/query` endpoints~~ ✓
2. ~~Local retrieval against Qdrant corpus~~ ✓
3. ~~LangGraph workflow nodes + Ollama LLM synthesis~~ ✓
4. ~~Streamlit UI~~ ✓
5. ~~Docker Compose for full-stack local run~~ ✓

Phases 7–11 (streaming, full-text ingestion, retrieval eval, rerank/hybrid, generation eval) are ordered in [`docs/roadmap.md`](docs/roadmap.md). Phase 7 (streaming) is merged (PR #11). Phase 8 (full-text ingestion) is merged (PR #12). Phase 9 (retrieval evaluation) is merged (PR #13; ADR-0023/0024/0025; the BGE query prefix is the new default). Phase 10 (rerank and hybrid) is merged (PR #14, verified: Codex review, security review and code review; ADR-0026/0028): the MiniLM reranker is on by default (retrieve 20, keep 5; ADR-0026), hybrid search and smaller chunks were measured and not adopted (ADR-0028, Proposed); Phase 11 (generation and safety eval) is done on branch `phase-11-generation-safety-eval`, not yet merged; ADR-0029 to ADR-0032 await the owner's review. Open: no recorded run of the full Compose stack with both models, no recorded security review of the app changes, the follow-ups in [`docs/roadmap.md`](docs/roadmap.md), and from Phase 10 the LangSmith sync of the golden set (hash `0c62886fd489`) and the owner review of ADR-0028. Write each phase's ADRs during that phase's planning, not in advance.

### Working process

Each phase runs in four stages: **Discuss → Plan → Execute → Verify**, each in a fresh session and each handing off through a short file in `docs/phases/NN-name/`. Stages, gates and templates are in [`docs/workflow.md`](docs/workflow.md). Small changes (no new ADR, dependency or shared interface, ≈ ≤ 3 files) skip the process: do them directly, then run the quality gates.

### API contract

`GET /health` → `{"status": "ok"}`

`POST /query` — accepts `{"question": "..."}`, returns `{"answer", "citations", "confidence", "grounded", "debug"}`.

`POST /query/stream` — same body; SSE events `step_start {node}`, `step_end {node, elapsed_ms}`, `citations {citations, confidence}`, `reasoning {text}` (OCC answer model only, before the first `token`), `token {text}`, `error {message}`, `final` (= the `/query` response, authoritative; streamed text may differ for OCC). Unsafe queries emit no `reasoning` and no `token`; `final` has `grounded: false`.

`debug` keys: `route`, `rewritten`, `rerank_model`, `rerank_top_score`, `rerank_fallback`, `safety_source` (`nearest_examples` | `fallback`; `phrases` only without a classifier), `answer_model` (null when no answer model ran), `grounding`, `references` (markers added for OCC, else empty). `debug.grounding`: `ok`, `not_covered`, `no_markers`, `bad_marker`, `uncited_paragraph`, `no_evidence`, `truncated`, `error`, `refused` (the contract also lists `unsupported`, never sent). `grounded` is true only for `ok`. Change the shape only together with `contracts/query-stream-events.json`.

`GET /model/status` → `{"warm", "model", "estimated_warmup_seconds", "answer_model", "answer_model_warm"}`; `warm` only when both models are.

Unsafe medical queries (diagnosis, treatment, patient advice) must return a refusal response with `"grounded": false` and `"route": "unsafe_medical_advice"` in debug. Research questions about AI models *performing* diagnosis are allowed — only requests for personal medical advice (about the asker or a person they describe) are refused.

## Testing

Tests use `httpx.AsyncClient` with `ASGITransport` (in-process, no running server needed). `pytest-asyncio` is configured in `auto` mode — no `@pytest.mark.asyncio` decorator required. LLM calls must use a mock provider; never require a live Ollama or external API in the test suite. Tests must not require a LangSmith account; leave `LANGSMITH_TRACING` unset in tests and CI. Tests must not need a live Ollama, Gemini, LangSmith or Qdrant, and never load a real Hugging Face model (embedder, reranker, NLI); `tests/conftest.py` holds the fakes and guards.

## Coding standards

- Type hints are mandatory on all shared interfaces.
- Use domain-driven names: `query_rewriter`, `grounding_validator`, not generic utilities.
- Do not add LangChain or heavy frameworks without explicit approval.
- Naming: `snake_case` for functions/modules, `PascalCase` for classes.
- Python version: 3.14 (see `.python-version`).

## Quality gates

All five must pass before a PR is mergeable (enforced in CI via GitHub Actions):
- `pytest`
- `ruff check .`
- `mypy app/`
- `bandit -r app/`
- `pip-audit`

## Absolute constraints

- No patient data, personal health information, or clinical decision support — ever.
- No secrets committed to Git. Use environment variables (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_ANSWER_MODEL`, `OLLAMA_THINK`, `OLLAMA_NUM_CTX`, `LLAMA_ARG_CACHE_RAM` (read by Ollama, not by the app), `EMBEDDING_MODEL`, `EMBEDDING_QUERY_PREFIX`, `RERANKER_MODEL`, `PAPERS_DIR`, `PARSED_DIR`, `PDF_DIR`, `LLM_PROVIDER`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `QDRANT_URL`, `LOG_LEVEL`, `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, optional `LANGSMITH_ENDPOINT` for the EU region). Commit `.env.example`, never `.env`.
- Do not make clinical claims in any generated output.
