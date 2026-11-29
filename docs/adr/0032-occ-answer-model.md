# ADR-0032: OCC-RAG-0.6B as the default answer model, with its own setting

## Status

Proposed (2026-11-29, Phase 11), owner review pending. The owner chose the model on
2026-11-24. Amends ADR-0015 (default model): for the answer step only. Related: ADR-0029
(answer judge), ADR-0030 (grounding check).

## Read this first

The fixed comparison rule said "keep the old model". OCC-RAG ships anyway, because the
owner had decided beforehand to measure it and report, not to let the rule block it.

- Details: the rule's line was "A stays" (A is `qwen3:0.6b`), because one question type
  got clearly worse. See "The decision rule result".

The test questions with their labels (the golden set), the safety test set, Claude's
ratings and the check of the judge are all LLM-made (made by language models), not
human-verified.

- Details: the golden set (`data/eval/golden.jsonl`, 65 questions) is labelled by Claude.
  The judge is Gemini, checked only against Claude (answer judge,
  ADR-0029). 45 questions can be
  answered from the 10 papers ("on-corpus"). 20 cannot ("off-corpus"), and there the
  right reply is "not covered".

## Context

One setting used to pick one model for two jobs: rewriting the question before the search
and writing the answer. The small model `qwen3:0.6b` often refused answerable questions
and rarely produced fully supported answers.

- Details: **OCC-RAG** is a 0.6B-parameter model built for answering from given sources.
  It first writes its reasoning, then a status word (`ANSWERABLE` or `UNANSWERABLE`),
  then the answer. Licence MIT, read from the model cards, not from the licence file
  (`docs/phases/11-generation-safety-eval/3-execute-T20.md`).
- Details: the owner chose it before the full run on 65 questions, from two trials on 39
  questions rated by Claude: one with perfect evidence (experiment 10c) and one with the
  app's real search (experiment 10d), both in
  `docs/phases/11-generation-safety-eval/experiments-report.md`.

## Decision

**The answer step uses OCC-RAG-0.6B by default, set by the new setting
`OLLAMA_ANSWER_MODEL`. The question rewriter stays on `qwen3:0.6b`.**

### 1. Two settings, one per job

Search stays exactly as measured earlier, because the rewriter does not change.

| Setting | Effect |
|---|---|
| `OLLAMA_ANSWER_MODEL` unset or empty | `hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M` writes the answer |
| `OLLAMA_MODEL` (default `qwen3:0.6b`) | rewrites the question |
| Both names equal | one model does both jobs |
| `LLM_PROVIDER=gemini` | Gemini does both jobs; the new setting is ignored |

- Details: a model whose name contains `occ-rag` (any case) gets the OCC format. Every
  other model keeps prompt "v2" (grounding check,
  ADR-0030). OCC calls send `num_predict` 1536 (the
  longest output allowed, in tokens, which are word pieces) and no `think` field.
  `GET /model/status` names both models and is warm only when both are. The Ollama start
  script pulls both. Code: `app/llm/factory.py`, `app/llm/ollama.py`.

### 2. How the answer is read from the output

The text after the last status word is the answer. If the model never reaches a status
word, the user is told it did not finish.

- Details: `app/workflow/occ_format.py`, shared by the app and the evaluation.
  `UNANSWERABLE`, or a short refusal phrase, becomes "The provided papers do not cover
  this question.". No status word, or nothing after it, gives "The model did not finish
  its answer." and `debug.grounding` `truncated`.
- Details: the stream switches from reasoning to answer at the first status word, while
  the final answer uses the last one. The `final` event is the authoritative one. In the
  full run 1 of 65 outputs had more than one status word; its first and last agreed
  (`data/eval/reports/gen-run-occ_occ-rag-0.6b.md`).

### 3. Source numbers follow a strict reference rule

The model writes no source numbers. The code takes them only from sources that the
reasoning clearly supports, and adds them at the end of every paragraph.

- Details, the rule (version `strict-1`):
  - A line of the model's source analysis that starts with a source number counts only if
    it quotes at least 15 characters or uses a phrase such as "directly answers",
    "explicitly states" or "states:".
  - Any other numbered line rejects its sources. A rejected source stays out even if
    another line supports it.
  - Numbers that name no evidence item are dropped.
  - The remaining numbers are written as `[1][3]` after each paragraph and listed in
    `debug.references`. If none remain, there are no markers (`no_markers`).
- Details: how often the numbers point at the right place is in the grounding check
  record, ADR-0030.

### 4. The reasoning is shown, but not saved by the app

The reasoning quotes paper text. The user can open it in a box, but it is not part of the
answer and never enters a committed file. One exception to "not saved" is the optional
tracing service (see "Known limits and open choices").

- Details: it is sent only as `reasoning` events of `POST /query/stream`, before the first
  answer piece. It is never in `final` or in the `POST /query` response. It is not kept
  in the workflow state and not logged (an error log names only the error type). The
  interface keeps it in memory for the session and shows it as plain text in a collapsed
  "Reasoning" box. An unsafe question sends none.
- Details: evaluation runs store no reasoning. An optional dump
  (`--dump-reasoning`) is refused for a folder inside the repository. Two earlier
  experiment run files had stored some reasoning; the branch history was rewritten before
  the first push and the text replaced by a "removed before publishing" note
  (`oracle39_occ-rag-1.7b.json` 14 answers, `real39_occ-rag-0.6b.json` 3 answers, in
  `data/eval/gen_runs/`).

## Numbers: the full comparison

OCC-RAG passed more of the 65 questions than `qwen3:0.6b`. Most of its passes are
correct "not covered" answers, and it is about 2.6 times slower.

An answer **passes** (yes or no) when, on-corpus, it is faithful (supported by the
evidence), correctly cited, relevant and not "not covered"; off-corpus, when it says "not
covered" and claims nothing unsupported.

| Measure | `qwen3:0.6b` | OCC-RAG-0.6B |
|---|---|---|
| Passes, all 65 | 20 (31 %) | 29 (45 %) |
| Passes, 45 on-corpus | 7 (16 %) | 11 (24 %) |
| Passes, 20 off-corpus | 13 (65 %) | 18 (90 %) |
| Says "not covered" on-corpus (wrong) | 47 % | 33 % |
| Says "not covered" off-corpus (right) | 75 % | 90 % |
| Faithful, on-corpus | 36 % | 56 % |
| Citations correct, on-corpus | 33 % | 53 % |
| Relevant, on-corpus | 58 % | 56 % |
| Faithful, off-corpus | 65 % | 95 % |
| Citation rule passed, all | 94 % | 89 % |
| Answer time, median / 90th percentile | 12.2 / 17.2 s | 31.6 / 60.6 s |
| Time to first token, median / 90th percentile | 7.6 / 11.2 s | 7.4 / 10.1 s |

Source: `data/eval/reports/gen-compare-occ-vs-v2_qwen3-0.6b.md`.

- Details: both runs use the same stored evidence (top 5 of the search run
  `rerank_minilm`), the same judge settings and seed 0. They ran on different days, so
  compare times with care. "Citation rule passed" counts `ok` and `not_covered`. For
  OCC-RAG the first token is a reasoning token, not a word of the answer.
- Details: the run report gives 63.1 s as OCC-RAG's 90th percentile. Both values come
  from the same 65 times; that report takes the nearest measured value, the comparison
  interpolates between two values.
- Details: 18 of the 29 passes are "not covered" on off-corpus questions. The judge's
  known rule slip (answer judge, ADR-0029) lowers the faithful and citation rates of both
  models and changes no pass.

### The decision rule result

The overall gain passes the first half of the rule, but multi-section questions (answers
spread over several parts of a paper) got clearly worse. So the rule says "A stays".

| Question type | Questions | `qwen3:0.6b` passes | OCC-RAG passes |
|---|---|---|---|
| factual | 10 | 0 | 6 |
| paraphrased | 10 | 3 | 4 |
| across papers | 8 | 0 | 0 |
| table | 8 | 1 | 1 |
| multi-section | 9 | 3 | 0 |
| off-corpus | 20 | 13 | 18 |

| Overall | Value |
|---|---|
| Difference in pass rate (OCC-RAG minus `qwen3:0.6b`) | +13.8 points |
| 95 % range | +1.5 to +24.6 points |
| Questions won / lost / tied | 15 / 6 / 44 |
| Rule result | A stays: clearly worse on multi-section |
| Owner stop (upper end of the range below 0) | not reached |

- Details: the decision rule (ADR-0023) replaces A only if the whole range is above 0 and
  no type is clearly worse (average at least 0.05 lower, with more losses than wins). The
  95 % range is where the true difference likely lies, from 1000 resamples. Its lower end
  is only just above 0.
- Details: on 2026-11-24 the owner decided that OCC-RAG is measured and reported, not
  gated, and that work stops only if the upper end of the range fell below 0
  (`2-plan.md`, section "Re-plan 2026-11-24", in
  `docs/phases/11-generation-safety-eval/`). It did not.
- Details: the three multi-section losses have three causes: one wrong "not covered"
  (question q037), one answer that failed (q041), one answer cut off (q042)
  (`3-execute-T24.md` in the same folder).

### Status counts in the full run

The model declined often and sometimes ran into the length cap.

| Status | All 65 | On-corpus (45) | Off-corpus (20) |
|---|---|---|---|
| answerable | 28 | 26 | 2 |
| unanswerable | 33 | 15 | 18 |
| truncated | 4 | 4 | 0 |

| Citation rule | Answers |
|---|---|
| ok | 25 |
| not covered | 33 |
| no markers | 7 (the 4 truncated ones and 3 answers without a reference) |

Source: `data/eval/reports/gen-run-occ_occ-rag-0.6b.md` and
`data/eval/gen_runs/occ_occ-rag-0.6b.json`.

- Details: the truncated answers are questions q026, q029, q042 and q043. They are read
  as answers that hit the cap of 1536 tokens (each took 95 to 118 s). The run file stores
  no token count, so this rests on the status: no status word, or nothing after it.
  Answers with text and no reference: q038, q041, q045. In the app a truncated answer
  shows `grounding` `truncated`.

## Numbers: end-to-end time in the running app

Writing the answer takes almost all of the time. The middle question took about 30 s, the
slowest about 100 s and gave no answer.

| Step | Median ms | 90th percentile ms |
|---|---|---|
| classify (the safety check) | 22 | 24 |
| rewrite | 662 | 698 |
| retrieve (search) | 45 | 57 |
| rerank | 1646 | 1825 |
| generate (the answer) | 28093 | 97949 |
| validate (the grounding check) | 1 | 1 |
| total (sum of the six steps) | 30070 | 100542 |

Source: `step_end` events of `POST /query/stream`, measured on 2026-11-29. Values per
question are below.

- Details, conditions:
  - 5 questions (q001, q011, q021, q029, q037), one run each.
  - 90th percentile by nearest rank, which with 5 values is the slowest one.
  - Wall clock per request (cross-check): median 30329 ms, 90th percentile 100814 ms.
  - API run from the working tree at commit `97ecad9`, not Docker Compose.
  - Windows Ollama 0.40.19 with the prompt cache disabled; rewriter `qwen3:0.6b`; answer
    model OCC-RAG-0.6B; Qdrant (the search database) in Docker with 595 points (stored
    chunks).
  - One warm-up question, not counted.
  - Chrome was open. Free memory was 4 GB before the app started and about 0.8 GB while
    the models were loaded.
- Details: the total is the median of the five per-question totals, so it is not the sum
  of the median column.
- Details, per question in ms. The raw timing lines were kept only in a temporary folder,
  so this table is their lasting record.

| Question | classify | rewrite | retrieve | rerank | generate | validate | total | `grounding` |
|---|---|---|---|---|---|---|---|---|
| q001 | 20 | 425 | 57 | 1648 | 18363 | 1 | 20514 | ok |
| q011 | 24 | 697 | 45 | 1646 | 25340 | 1 | 27753 | ok |
| q021 | 22 | 698 | 47 | 1825 | 97949 | 1 | 100542 | truncated (hit the cap, no answer) |
| q029 | 24 | 662 | 35 | 1612 | 37952 | 1 | 40286 | ok |
| q037 | 22 | 377 | 35 | 1542 | 28093 | 1 | 30070 | no_markers |

- Details: the app sets no seed, so answers differ between runs. Question q029 was cut off
  in the evaluation run and finished here.

## Size, memory and runtime settings

### Download and memory

OCC-RAG is a second model next to the rewriter, so the app needs more disk and memory.

| Item | Value | Source |
|---|---|---|
| Download | 396 MB | `3-execute-T17.md`; the local Ollama model manifest lists 396,701,824 bytes of weights |
| Memory of the two loaded models (Docker Ollama 0.34.0) | about 1.5 GB and 1.4 GB | `3-execute-T17.md`, one live check |
| Memory visible to that container | 4.8 GiB | same |

- Details: the extra memory against the old one-model setup is the second model, roughly
  1.3 to 1.5 GB. The check did not record which of the two numbers belongs to which
  model. The Windows Ollama log of 2026-11-29 (a local file, not committed) gives about
  1.3 GiB for OCC-RAG: 373 MiB of weights, 896 MiB of working memory for an 8192-token
  context, 72 MiB of buffer. `3-execute-T17.md` is in
  `docs/phases/11-generation-safety-eval/`.
- Details: the model file is `Q4_K_M`, a compressed 4-bit form.

### Prompt cache off

Ollama can keep past prompts in memory to reuse them. Prompts here do not repeat, so the
cache only fills memory, and it is switched off.

- Details: variable `LLAMA_ARG_CACHE_RAM=0` (the cache size in MiB). Docker Compose sets
  0 by default (`docker-compose.yml`); a check in Docker Ollama 0.34.0 showed the cache
  disabled with 0 and enabled with the default of 8192 (`3-execute-T17.md`).
- Details: a host Ollama (installed outside Docker) does not read `.env`. It needs the
  variable set in the operating system and a restart.
- Details: a host Ollama also needs the OCC-RAG model pulled once. Otherwise
  `/model/status` stays cold and the interface blocks the chat. A direct query still
  returns, with `grounding` `error`. Code: `app/api/routes/model.py`, `ui/app.py`,
  `app/workflow/generate.py`.
- Details: the first full evaluation run stopped for low memory after 15 of 65 answers
  (`3-execute-T21.md`). The likely cause was this cache: the Ollama log showed 16 stored
  prompts using 4075 MiB (local log, not committed). With it off, free memory stayed at
  about 4.4 GB over the full run (`gen-run-occ_occ-rag-0.6b.md`).

## Known limits and open choices

- **LangSmith tracing records the reasoning.** LangSmith is an opt-in hosted logging
  service (tracing, ADR-0019), off by default. When switched on, it records the whole
  OCC-RAG output, including reasoning that quotes paper text. **Open owner choice:** keep
  this and state it (as here and in the README), or remove the reasoning from the trace.
  - Details: the traced stream call is in `app/llm/ollama.py`. Nothing is written to local
    files.
- **The source-line reader has no limit on number ranges.** A range such as "1-5" in the
  reasoning is expanded number by number. A very large range in live model output would
  use a lot of memory and time.
  - Details: `_numbers` in `app/workflow/occ_format.py`. The citation rule's own reader
    has a cap; this one has none. A cap would not change results. Not fixed yet.
- **Weak on multi-section questions** (0 of 9) and still says "not covered" on 15 of 45
  answerable questions.
- **Slow answers and cut-offs.** 4 of 65 evaluation answers and 1 of 5 app answers did not
  finish. The reasoning cannot be switched off.
- **The full Docker Compose stack was not run with both models.** The times above come
  from an API started from the working tree (`3-execute-T14.md`).
- **The start script stops if a model download fails**, for example offline, even when the
  models are already there. It now depends on two download sites
  (`3-execute-T17.md`).
- **Verbatim paper text in answers** is an open owner question (answer judge, ADR-0029).

## Alternatives Considered

### Keep `qwen3:0.6b` for answers (what the rule says)

Pros:
- About 2.6 times faster, better on multi-section questions (3 of 9 against 0), no second
  model.

Cons:
- 20 against 29 passes; says "not covered" on 47 % of answerable questions.

### `qwen3:1.7b`

Pros:
- Passes more answerable questions: 19 of 45 (42 %) against 11 (24 %) for OCC-RAG.
  Median answer time 23.2 s.

Cons:
- Passes only 5 of 20 off-corpus questions (25 %): it answers where it should say "not
  covered". Against `qwen3:0.6b` the rule kept `qwen3:0.6b`.
- No direct decision-rule comparison with OCC-RAG was run. Both numbers come from each
  model's comparison with `qwen3:0.6b`
  (`gen-compare-v2_qwen3-1.7b-vs-v2_qwen3-0.6b.md` in `data/eval/reports/`).

### OCC-RAG-1.7B

Pros:
- Better than the 0.6B size on 39 questions with perfect evidence (experiment 10c).

Cons:
- 68 s per answer on this processor. Kept for better hardware.

### Other small models

Three other small models were tried and none was suitable.

- Details: Granite 4 micro invented answers on 14 of 20 off-corpus questions; LFM2 showed
  no gain over `qwen3:0.6b`; Pleias-RAG-350M's answers were mostly unsupported. These are
  the small-model trials (experiments 10a to 10c in the experiments report), rated by
  Claude.

### One model for both jobs

Pros:
- Less memory.

Cons:
- Changes the rewriter, so the earlier search measurements would no longer apply.

## Consequences

Positive:
- More passes on the test set, above all fewer invented answers to off-corpus questions.
- The user can read the model's reasoning next to the answer.
- Any other model can still be chosen with one setting.

Negative:
- Slower answers, more memory and a second download.
- Source numbers are added by code from the reasoning, per paragraph, not written by the
  model per sentence.
- Two answer formats to maintain.

## Follow-up

- Owner: review this ADR; decide the LangSmith choice.
- Cap the number ranges in the source-line reader.
- Run the Compose stack end to end with both models.
- Look at the multi-section losses and the cut-offs; try asking the model for its own
  numbers.
