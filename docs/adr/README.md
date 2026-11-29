# Architecture Decision Records

| # | Title | Status | Supersedes / Superseded by |
|---|---|---|---|
| [0001](0001-constrained-rag.md) | Use constrained agentic RAG instead of full deep research | Accepted | |
| [0002](0002-docker-before-k8.md) | Use Docker Compose before Kubernetes | Accepted | |
| [0003](0003-avoid-patient-data-and-clinical-decision-support.md) | Avoid patient data and clinical decision support | Accepted | |
| [0004](0004-fastapi-backend.md) | Use FastAPI for the backend | Accepted | |
| [0005](0005-use-qdrant-for-vector-search.md) | Use Qdrant for vector search | Accepted | |
| [0006](0006-use-streamlit-for-mvp-ui.md) | Use Streamlit for MVP UI | Accepted | |
| [0007](0007-use-ollama-as-default-local-llm-provider.md) | Use Ollama as default local LLM provider | Accepted | Extended by 0016 |
| [0008](0008-use-langgraph-for-explicit-agent-workflow.md) | Use LangGraph for explicit agent workflow | Accepted | |
| [0009](0009-use-pytest-ruff-mypy-for-quality-gates.md) | Use pytest, ruff, and mypy for quality gates | Accepted | |
| [0010](0010-use-github-actions-for-ci.md) | Use GitHub Actions for CI | Accepted | |
| [0011](0011-default-ollama-model-qwen25-3b.md) | Use qwen2.5:3b as default Ollama model | Superseded | Superseded by 0013 (then 0015) |
| [0012](0012-embedding-provider-protocol.md) | EmbeddingProvider Protocol for decoupled embedding inference | Accepted | |
| [0013](0013-upgrade-default-model-qwen35-4b.md) | Upgrade default Ollama model to qwen3.5:4b | Superseded | Supersedes 0011; superseded by 0015 |
| [0014](0014-llm-provider-protocol.md) | LlmProvider Protocol for decoupled LLM inference | Accepted | |
| [0015](0015-default-model-qwen3-06b-no-thinking.md) | Default model qwen3:0.6b with thinking disabled | Accepted | Supersedes 0011, 0013; amended by 0032 (answer step) |
| [0016](0016-optional-hosted-llm-provider.md) | Optional hosted LLM provider (Gemini) behind LLM_PROVIDER | Accepted | Extends 0007; amended by 0029 |
| [0017](0017-sse-query-stream-endpoint.md) | SSE `POST /query/stream` and its event schema | Accepted | |
| [0018](0018-stream-on-llm-provider.md) | `stream()` on the LLM provider interface | Accepted | Amends 0014 |
| [0019](0019-langsmith-opt-in-observability.md) | LangSmith for observability and evaluation (opt-in) | Accepted | |
| [0020](0020-pdf-parser.md) | Docling as the PDF parser for full-text ingestion | Accepted | |
| [0021](0021-structure-aware-chunking.md) | Chunking with Docling's HybridChunker, chunk/citation identity | Accepted (revised in Execute) | |
| [0022](0022-default-embedder-bge-small.md) | Default embedder `bge-small-en-v1.5`, dimension from the model | Accepted | Extends 0012 |
| [0023](0023-golden-set-methodology.md) | Golden-set methodology for retrieval evaluation | Accepted (amended in Phase 10: golden set v2) | |
| [0024](0024-eval-dataset-versioning-and-runner.md) | Eval dataset versioning and retrieval eval runner | Accepted | Extends 0019 |
| [0025](0025-retrieval-defaults-after-eval.md) | Retrieval defaults after the Phase 9 evaluation (threshold, top_k, rewrite, embedder, query prefix) | Accepted | Amends 0022, 0012 |
| [0026](0026-reranker.md) | Reranker: MiniLM, depth 20, rewritten query, no refusal rule | Accepted | Follows 0025 |
| [0028](0028-hybrid-search.md) | Hybrid search (BM25 plus dense, RRF) and chunk size measured, not adopted | Proposed (owner review pending) | Follows 0026 |
| [0029](0029-answer-judge.md) | Answer judge: Gemini flash-lite, one fixed rubric, checked against Claude | Proposed (owner review pending) | Amends 0016 |
| [0030](0030-grounding-check.md) | Grounding check: citation rule adopted, support check not adopted | Proposed (owner review pending) | |
| [0031](0031-safety-classifier.md) | Safety classifier: nearest examples, phrase list as fallback | Proposed (owner review pending) | |
| [0032](0032-occ-answer-model.md) | OCC-RAG-0.6B as the default answer model, with its own setting | Proposed (owner review pending) | Amends 0015 |

ADR-0027 is not used: it was reserved for a refusal signal that Phase 10 did not adopt (see ADR-0026).

See [0000-template.md](0000-template.md) for the ADR format.
