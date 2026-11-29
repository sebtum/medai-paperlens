# API reference

Endpoints, stream events, and how an answer is marked grounded or refused.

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
([grounding check, ADR-0030](adr/0030-grounding-check.md)).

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
  ([safety classifier, ADR-0031](adr/0031-safety-classifier.md), Proposed).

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

The event shapes and debug values are fixed in [`contracts/query-stream-events.json`](../contracts/query-stream-events.json). The steps run in this order: `classify`, `rewrite`, `retrieve`, `rerank`, `generate`, `validate` (the UI shows the rerank step as "Reranking passages"). Unsafe queries emit no `reasoning` and no `token` events; `final` carries the refusal. A client disconnect cancels the workflow and the LLM request. Try it: `curl -N -X POST localhost:8000/query/stream -H "content-type: application/json" -d "{\"question\": \"vision transformers for chest X-rays\"}"`.

Tracing is opt-in: set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` (and optionally `LANGSMITH_PROJECT`). Unset, no client is created and tracing sends nothing. **With tracing switched on, LangSmith records the prompts (which hold paper text) and the whole OCC-RAG output, including the reasoning that quotes paper text.** Nothing extra is stored locally.
