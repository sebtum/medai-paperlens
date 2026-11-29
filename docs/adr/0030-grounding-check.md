# ADR-0030: Grounding check (citation rule adopted, support check not adopted)

## Status

Proposed (2026-11-29, Phase 11), owner review pending. The support check decision itself
was taken by the owner on 2026-11-28. Related: ADR-0029 (answer judge), ADR-0032
(OCC-RAG answer model).

## Read this first

The test questions with their labels (the golden set), the safety test set, Claude's
ratings and the check of the judge are all LLM-made (made by language models), not
human-verified.

- Details: the golden set (`data/eval/golden.jsonl`, 65 questions) is labelled by Claude.
  The judge is Gemini, checked only against Claude (answer judge,
  ADR-0029).

## Context

Every answer carries a yes/no flag called `grounded`. Before this phase it was true as
soon as there was evidence and the answer was not empty, so it said nothing.

- Details: two checks were candidates. The **citation rule** looks only at the source
  numbers such as [1] and reads no paper text. The **support check** asks a small local
  model whether the cited chunk (a piece of a paper) really implies the sentence that
  cites it.

## Decision

**An answer is marked grounded only when its source numbers pass the citation rule. The
support check was measured and is not adopted.**

### 1. The citation rule decides

It is cheap and predictable. It shows that an answer cites existing evidence items, not
that the answer is true.

- Details: `check_citations` in `app/workflow/grounding.py`, called by
  `app/workflow/validate.py`. Accepted marker forms: `[1]`, `[1, 3]`, `[1][3]`, `[1-2]`.
  It checks, in this order: is there any marker; is the answer only the fixed "not
  covered" sentence; does every number name an evidence item the model saw; does every
  paragraph with two or more sentences have a marker.
- Details: a rule that cannot run gives the value `error`. It never fails the request.

### 2. The response says why

A debug field, `grounding`, gives the reason. `grounded` is true only for `ok`.

| `debug.grounding` | Meaning | `grounded` |
|---|---|---|
| `ok` | Markers present and in range; no paragraph of two or more sentences lacks one | true |
| `not_covered` | The answer says the papers do not cover the question, with nothing else to check | false |
| `no_markers` | No source number | false |
| `bad_marker` | A source number that names no evidence item | false |
| `uncited_paragraph` | A paragraph of two or more sentences without a number | false |
| `no_evidence` | Search found nothing; no model was called | false |
| `truncated` | OCC-RAG did not finish its answer | false |
| `error` | Writing the answer, the workflow or the check failed | false |
| `refused` | Unsafe question (safety classifier, ADR-0031) | false |

- Details: the list is fixed in `contracts/query-stream-events.json` and checked by
  `tests/test_stream_contract.py`. The contract also lists `unsupported` and the key
  `unsupported_sentences` for the support check. The app never sends them.
- Details: for `not_covered` the user interface shows a neutral note ("The papers do not
  cover this question.") instead of the "Not grounded" warning. The owner decided that a
  "not covered" answer is not grounded (`2-plan.md`,
  `docs/phases/11-generation-safety-eval/`).

### 3. Prompt "v2" asks for markers

Models other than OCC-RAG get a new written instruction that asks for source numbers and
for one fixed sentence when the evidence does not answer.

- Details: the sentence is "The provided papers do not cover this question." The prompt
  asks for 2 to 4 sentences, a number after every sentence and only facts from the
  evidence. Frozen as `v2`, sha256 (a short fingerprint of the text) `970b9137bc6b`. Code:
  `app/workflow/generate.py`.
- Details: the plan said to stop if no draft gave real answers on at least 6 of 7 test
  questions with `qwen3:0.6b`. The best draft gave 3 clean ones. The owner chose to freeze
  the first draft anyway (`docs/phases/11-generation-safety-eval/3-execute-T8.md`). These
  10 draft questions are part of the 65, so `v2` has a small home advantage.

### 4. OCC-RAG gets markers added by code

OCC-RAG writes no source numbers of its own. The code reads which sources the model's
reasoning relied on and adds them at the end of every paragraph.

- Details: the prompt layout, the reference rule and the marker format are described in
  the answer model record, ADR-0032. Code: `app/workflow/occ_format.py`. The fixed "not
  covered" sentence is also put in by the code.
- Details: the judge counts end-of-paragraph numbers for every sentence of the paragraph
  (answer judge, ADR-0029).

## Numbers

### What the new prompt changed

The old prompt almost never produced source numbers. The new one does.

| Citation rule on 65 answers, `qwen3:0.6b` | Old prompt | New prompt |
|---|---|---|
| ok | 12 | 33 |
| not covered | 0 | 28 |
| no markers | 45 | 2 |
| bad marker | 0 | 2 |
| uncited paragraph | 8 | 0 |

Sources: `data/eval/reports/gen-run-v1_qwen3-0.6b.md` and
`gen-run-v2_qwen3-0.6b.md` in the same folder.

- Details: this table is about form only. The plan listed a comparison of the two prompts
  by the decision rule (ADR-0023). It was not made: the owner decided on 2026-11-23 not
  to judge the old prompt in full
  (`docs/phases/11-generation-safety-eval/experiments-report.md`). Only its 14
  calibration answers were judged.

### The grounding options

For the OCC-RAG answers the two checks together agree best with the judge. They also
reject many answers the judge accepts. **Kappa** is agreement after removing luck (1
full, 0 luck); the brackets give the 95 % range.

OCC-RAG, 65 answers (12 rated by Claude):

| Option | Agreement with judge "faithful" | Agreement with Claude "faithful" | Time per answer, median / 90th percentile |
|---|---|---|---|
| Citation rule alone | +0.40 (+0.21 to +0.63) | +0.43 (+0.23 to +1.00) | 0.021 / 0.060 ms |
| Support check alone | +0.18 (-0.06 to +0.41) | +0.56 (-0.13 to +1.00) | 271 / 771 ms |
| Rule and support check | +0.46 (+0.24 to +0.66) | +0.80 (+0.43 to +1.00) | not timed on its own |
| For scale: reject every answer with something to check | +0.13 (-0.10 to +0.36) | +0.56 (-0.13 to +1.00) | no model |

New prompt on `qwen3:0.6b`, 65 answers (13 rated by Claude):

| Option | Agreement with judge "faithful" | Agreement with Claude "faithful" | Time per answer, median / 90th percentile |
|---|---|---|---|
| Citation rule alone | +0.04 (-0.06 to +0.16) | -0.15 (-0.44 to -0.11) | 0.092 / 0.157 ms |
| Support check alone | +0.38 (+0.16 to +0.60) | +0.84 (+0.52 to +1.00) | 680 / 1259 ms |
| Rule and support check | +0.38 (+0.15 to +0.60) | +0.70 (+0.32 to +1.00) | not timed on its own |
| For scale: reject every answer with something to check | +0.41 (+0.20 to +0.63) | +0.84 (+0.52 to +1.00) | no model |

Source: `data/eval/reports/gen-support.md`.

- Details: "median" is the middle answer; nine in ten answers were faster than the 90th
  percentile. The support check times cover only answers with a sentence to check (25 and
  35). "Something to check" means at least one sentence with a source number.
- Details: in this report the citation rule "passes" both `ok` and `not_covered`. The app
  is stricter: `grounded` is true only for `ok`.
- Details: the Claude columns rest on 12 and 13 answers, of which only 3 and 6 had a
  sentence to check. They say very little.
- Details: processor only, no graphics card. In the app the whole check step took 1 ms
  (median, 5 questions, answer model, ADR-0032).

### Why the support check was not adopted

It said "not supported" to almost every answer it read, including most answers the judge
accepts. It scores about the same as rejecting those answers unread.

| Measure | OCC-RAG | `qwen3:0.6b` |
|---|---|---|
| Answers with every cited sentence supported | 2 of 25 | 1 of 35 |
| Unfaithful answers it rejected (judge) | 10 of 10 | 25 of 26 |
| Faithful answers it rejected (false alarms) | 13 of 15 | 9 of 9 |
| Faithful answers rejected when added to the rule, all 65 | 13 of 44 (rule alone 0) | 10 of 29 (rule alone 1) |

| Control: sentences copied word for word from a cited chunk | Accepted |
|---|---|
| Model reads the whole chunk, as the check does | 13 of 99 |
| Model reads only the copied sentence | 99 of 99 |

Source: `data/eval/reports/gen-support.md`.

- Details: model `cross-encoder/nli-deberta-v3-xsmall` (a natural language inference
  model: it reads a passage and a sentence and says whether the passage implies it),
  Apache 2.0, 283 MB of weights (`data/eval/reports/gen-support-spike.md`). A sentence
  counted as supported when "implies" was the model's top answer. Nothing was tuned. The
  second candidate model was not measured for quality.
- Details: cutting long chunks does not explain it: 0 of 47 and 2 of 102 pairs were
  longer than the model's limit.
- Details: showing close calls as "uncertain" would change almost nothing: 0 of 25 and 1
  of 73 sentences were close calls.

### What "grounded" does and does not say

Many answers marked grounded are still judged wrong. The flag is about the form of the
citations.

| Answers with citation rule `ok` | Count | Judge: faithful | Judge: citations correct | Judge: passes |
|---|---|---|---|---|
| OCC-RAG | 25 | 15 | 14 | 11 |
| New prompt, `qwen3:0.6b` | 33 | 9 | 8 | 7 |
| New prompt, `qwen3:1.7b` | 58 | 23 | 25 | 20 |

Source: counted from the run files in `data/eval/gen_runs/` and the judgement files in
`data/eval/judgements/`. The OCC-RAG faithful and citation counts also appear in
`data/eval/reports/gen-support.md`.

### How good OCC-RAG's added numbers are

An earlier experiment found that the added numbers usually point at the right section, but
less often at the exact passage.

| On 22 answers, real search, strict reference rule | Value |
|---|---|
| Answers with at least one reference | 18 of 22 |
| Marked sources in a correct section | 95 % |
| Marked sources that are the exact labelled chunk | 73 % |

Source: `docs/phases/11-generation-safety-eval/experiments-report.md`, experiment 10d.

- Details: the strict rule was chosen after looking at these same answers, so it is tuned
  on this set and has no separate test set. The labels are LLM-made.

## Known limits

- **The support check reads a whole chunk.** That is the likely main reason it fails (see
  the control above). It also never sees the question, so very short answers such as a
  bare number were never accepted (0 of 7 checked sentences with fewer than 4 words).
- **The support check counts end-of-paragraph numbers for the last sentence only.** The
  judge counts them for every sentence. This skipped 5 sentences in 2 OCC-RAG answers and
  58 sentences in 18 `qwen3:0.6b` answers. Copying the numbers onto them changed no pass
  or fail. It must be settled before any adoption.
- **The citation rule reads no paper text.** An answer can be `ok` and wrong.
- **One-sentence paragraphs may be uncited.** The rule asks for a number only in
  paragraphs with two or more sentences, once the answer cites somewhere.
- **A mixed answer counts as `ok`.** An answer with the "not covered" sentence plus cited
  claims passes the rule.
- **OCC-RAG numbers are per answer, not per sentence.** Every paragraph gets the same set.

## Alternatives Considered

### Adopt the support check as built

Pros:
- Catches 10 of 10 and 25 of 26 of the answers with numbers that the judge rejects.

Cons:
- 23 of the 25 checked OCC-RAG answers would show as not grounded, 13 of them wrongly by
  the judge. A warning on nearly every cited answer tells the user little.
- Adds a model of about 300 MB and about 0.3 s per checked answer (0.8 s in slow cases).

### Keep the old check

Pros:
- No change.

Cons:
- The flag carries no information.

### Ask the language model to check itself, or use the Gemini judge in the app

Pros:
- Could read meaning, not only form.

Cons:
- Not measured as an app check. The judge is a hosted service, and the app is local first
  (local model by default, ADR-0007).

## Consequences

Positive:
- `grounded` now has one clear meaning and a stated reason when false.
- No extra model and almost no extra time in the app.

Negative:
- Unsupported claims with a valid source number still show as grounded.
- The support check code stays in the repository for the evaluation only
  (`SupportChecker`, `app/evaluation/support_eval.py`).

## Follow-up

- Build and measure a changed support check that reads single sentences or short passages,
  and the question for very short answers (owner decision 2026-11-28: later).
- Ask OCC-RAG for its own numbers inside the text, or attach numbers per sentence
  (untested).
