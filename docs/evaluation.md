# Running the evaluations

Commands and data files for the three evaluations. Headline results are in the [README](../README.md#results).

## Retrieval evaluation

A golden set of 65 questions and 164 labels (`data/eval/golden.jsonl`: 45 on-corpus, 20 off-corpus) scores retrieval by
Recall@k, MRR and nDCG@k over `(paper, section)` labels. The runner needs Qdrant with the
full-text corpus ingested (its pre-flight check fails on a mismatch), and Ollama only
to create new query rewrites. **The golden set is LLM-labelled:
Claude wrote and labelled it, and no human has verified it.** Treat the numbers as
indicative, not as proof. Method: [ADR-0023](adr/0023-golden-set-methodology.md),
[ADR-0024](adr/0024-eval-dataset-versioning-and-runner.md); outcome and the retrieval
defaults it led to: [ADR-0025](adr/0025-retrieval-defaults-after-eval.md); reranker:
[ADR-0026](adr/0026-reranker.md); hybrid search and chunk size (both measured, not
adopted): [ADR-0028](adr/0028-hybrid-search.md).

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
[judge](adr/0029-answer-judge.md),
[grounding check](adr/0030-grounding-check.md),
[answer model](adr/0032-occ-answer-model.md).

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
human-verified.** Result and limits: [safety classifier](adr/0031-safety-classifier.md).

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
([judge record](adr/0029-answer-judge.md)).
