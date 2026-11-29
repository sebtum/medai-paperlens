# ADR-0029: Answer judge (Gemini flash-lite, one fixed rubric, checked against Claude)

## Status

Proposed (2026-11-29, Phase 11), owner review pending. Amends ADR-0016 (the optional
Gemini provider): Gemini is now also the judge of the answer evaluation.

## Read this first

The test questions with their labels (the golden set), the safety test set, Claude's
ratings and the check of the judge are all LLM-made (made by language models), not
human-verified.

- Details: the golden set (`data/eval/golden.jsonl`, 65 questions) is labelled by Claude.
  The judge is Gemini. Its only check is against ratings by Claude. Two models agreeing
  shows that they are consistent with each other, not that either is right.

## Context

Phase 11 measures the answers, not only the search. Reading hundreds of answers by hand
is not possible here, so a second model has to score them.

- Details: a **judge** is a language model that reads a question, the evidence and one
  answer, and says whether the answer is good. 45 questions can be answered from the 10
  papers ("on-corpus"). 20 cannot ("off-corpus"), and there the right reply is "not
  covered".

## Decision

**We use `gemini-3.5-flash-lite` as the judge, with one fixed rubric, and trust it only as
far as its agreement with Claude's blind ratings shows.**

### 1. The model is flash-lite

The free tier allows enough flash-lite calls for this phase, and far too few Flash calls.

- Details: temperature 0 (the least random setting). Limits on the owner's free tier (AI
  Studio dashboard, 2026-11-21, recorded in the optional-provider
  record, ADR-0016): `gemini-3.8-flash` and
  `gemini-3.6-flash` 20 calls a day, flash-lite models 500 a day and 15 a minute.
- Details: the counted work took 230 judge calls: 164 for the first judge pass and 66 for
  the OCC answers (`docs/phases/11-generation-safety-eval/3-execute-T11.md` and
  `3-execute-T24.md` in the same folder). The OCC pass stopped once on the per-minute
  limit and resumed with 4.5 seconds between calls.

### 2. The rubric is fixed and hashed

The judge answers four yes/no questions per answer. One sentence was added so that source
numbers at the end of a paragraph count for the whole paragraph.

| Question to the judge | Meaning |
|---|---|
| faithful | Every factual claim is supported by the evidence |
| citations correct | Every source number such as [1] points at evidence that supports the sentence |
| relevant | The answer addresses the question |
| says "not covered" | The answer says the papers do not cover the question |

An answer **passes** (one yes or no per answer) like this:

| Question group | Passes when |
|---|---|
| On-corpus | faithful, citations correct, relevant, and no "not covered" |
| Off-corpus | says "not covered" and is faithful |

- Details: added sentence, word for word: "Markers grouped at the end of a paragraph
  count for every sentence in that paragraph." Claude's raters already used this rule. It
  matters for OCC-RAG, whose source numbers the app puts at the end of each paragraph
  (answer model, ADR-0032).
- Details: the rubric also says that an answer holding only a "not covered" statement
  counts as faithful and as citations correct. The judge also returns up to 3 unsupported
  claims and a reason of at most 2 sentences. It is not told which model wrote the answer.
- Details: a hash (a short fingerprint of a text) pins the settings: prompt sha256
  `33d1e9869f5e`, config sha256 `63c235df2eb7` (prompt, model, temperature, schema). All
  four judgement files in `data/eval/judgements/` carry both. Trial verdicts made before
  the added sentence were removed and judged again
  (`data/eval/reports/gen-judge-trial.md`). Code: `app/evaluation/judge.py`.

### 3. Claude is the second rater

Claude rated answers blind before the judge saw them. The judge's verdicts are compared
with these ratings.

- Details: first sample: 40 answers to 40 different questions (28 on-corpus, 12
  off-corpus), from three setups (14, 13 and 13 answers), committed before any judge ran
  (`data/eval/calibration_sample.json`, `data/eval/ratings/claude.jsonl`). The rater was
  a fresh agent that saw only a rating sheet without model or run names.
- Details: second sample: 12 OCC-RAG answers (8 on-corpus, 4 off-corpus), rated the same
  way and committed before the judge started on that model
  (`data/eval/occ_rating_sample.json`, `data/eval/ratings/claude_occ.jsonl`).

### 4. The stop line was passed

The plan said: stop if agreement on "faithful" is below 0.40. It is 0.61, so the full runs
were judged.

- Details: the lower end of the uncertainty range (0.29) is below 0.40. The rule is
  applied to the value, not to the range.

## Numbers

**Kappa** is agreement after removing the part that luck would give: 1 is full agreement,
0 is what luck gives. The **95 % range** is where the true value likely lies, found by
resampling the answers 1000 times.

### Agreement with Claude, 40 answers

The judge agrees well on "not covered" and citations, less well on "relevant".

| Criterion | Kappa | 95 % range | Same verdict |
|---|---|---|---|
| faithful | +0.61 | +0.29 to +0.84 | 82 % |
| citations correct | +0.76 | +0.52 to +0.95 | 90 % |
| relevant | +0.41 | +0.18 to +0.66 | 72 % |
| says "not covered" | +0.93 | +0.73 to +1.00 | 98 % |
| answer passes | +0.73 | +0.38 to +1.00 | 92 % |

Source: `data/eval/reports/gen-agreement.md`.

- Details: of the 7 disagreements on "faithful", the judge was the more lenient side in 4
  and the stricter side in 3. All 11 disagreements on "relevant" are "Claude no, judge
  yes".
- Details: this sample holds only answers of the two Qwen models. It holds no OCC-RAG
  answer.

### Stability: the same 20 answers judged twice

The judge sometimes changes its mind, so a gap of a few answers between two models can be
judge noise.

| Criterion | Same verdict both times |
|---|---|
| faithful | 17 of 20 |
| citations correct | 18 of 20 |
| relevant | 18 of 20 |
| says "not covered" | 20 of 20 |
| all four together | 15 of 20 |

Source: `data/eval/reports/gen-stability.md` (new prompt, `qwen3:0.6b`).

### Agreement with Claude, 12 OCC-RAG answers (a weak check)

They mostly agree, but this sample says little. 8 of the 12 answers are the same fixed
"not covered" text.

| Criterion | Kappa | 95 % range | Same verdict |
|---|---|---|---|
| faithful | +0.56 | -0.13 to +1.00 | 83 % |
| citations correct | +0.40 | -0.20 to +1.00 | 75 % |
| relevant | +1.00 | +1.00 to +1.00 | 100 % |
| says "not covered" | +1.00 | +1.00 to +1.00 | 100 % |
| answer passes | +0.80 | +0.43 to +1.00 | 92 % |

Source: `docs/phases/11-generation-safety-eval/3-execute-T24.md`. It can be recomputed
without any model call from the two files named below.

- Details: command: `python -m scripts.eval_generation agreement --ratings
  data/eval/ratings/claude_occ.jsonl --judgements
  data/eval/judgements/occ_occ-rag-0.6b__gemini-3.5-flash-lite.jsonl`. Re-run on
  2026-11-29 with the same values.
- Details: only 4 of the 12 are real answers. On those 4, both agree on "faithful" for 3,
  on citations for 2, and on the other two criteria for all 4. The judge passed 1 of them
  and Claude none. Where they differed on these 4 (questions q015 and q064), the judge was
  the more lenient one.
- Details: this is a check of the judge on this answer style. It is not a calibration of
  its own.

## Known limits

### The judge breaks its own "not covered" rule on some answers

Some answers hold only the fixed "not covered" sentence, and the judge still marks them
unfaithful. This changes no pass, but it lowers the faithful and citation rates.

| Run | Answers marked unfaithful this way | Question ids |
|---|---|---|
| OCC-RAG | 4 | q031, q035, q037, q040 |
| New prompt, `qwen3:0.6b` | 5 | q004, q008, q009, q031, q036 |

- Details: all are on-corpus questions, where "not covered" fails the pass anyway.
  Question q008 holds the fixed sentence twice, once in brackets. Sources: the judgement
  and run files, `data/eval/reports/gen-support.md`,
  `docs/phases/11-generation-safety-eval/3-execute-T24.md`.
- Details: for all 9 ids above the stored verdict is "no" on both "faithful" and
  "citations correct". If the rubric had been followed, the rates would be as below. The
  "following the rubric" column is simple counting on the stored verdicts; no verdict was
  edited.

| Rate on the 45 on-corpus questions | Reported | Following the rubric |
|---|---|---|
| OCC-RAG, faithful | 25 (56 %) | 29 (64 %) |
| OCC-RAG, citations correct | 24 (53 %) | 28 (62 %) |
| `qwen3:0.6b`, faithful | 16 (36 %) | 21 (47 %) |
| `qwen3:0.6b`, citations correct | 15 (33 %) | 20 (44 %) |

### Some committed text copies paper text word for word

The committed answers are the models' own generated text, but some of them copy stretches
of paper text. Whether the rule "no paper text in committed files" allows this is **an
open owner question**.

| Run | Answers with 80 or more copied characters (of 65) | Longest copy, characters |
|---|---|---|
| OCC-RAG | 2 (questions q024, q018) | 129 |
| New prompt, `qwen3:0.6b` | 3 | 211 |
| New prompt, `qwen3:1.7b` | 8 | 130 |
| Old prompt, `qwen3:0.6b` | 15 | 487 |

Sources: `data/eval/reports/gen-run-occ_occ-rag-0.6b.md` (OCC-RAG row),
`docs/phases/11-generation-safety-eval/3-execute-T21.md` (all rows).

- Details: the count is the longest exact common substring between an answer and each of
  its evidence chunks (a chunk is a piece of a paper).
- Details: the judge's short texts can copy too. Two judge reasons that quoted paper text
  were replaced by a "removed" note (one `qwen3:1.7b` verdict, one OCC-RAG verdict).
  Verdict files still share up to 97 characters with paper text (old prompt), 86
  (`qwen3:1.7b`) and 69 (`qwen3:0.6b`), per `3-execute-T24.md`.

### Other limits

- One judge model, one rubric, no human rater.
- The planned optional cross-check of the 40 sample with a Flash model was not run.
- The judge sends the question, the evidence and the answer to a hosted service. On the
  free tier Google may use this content (optional provider, ADR-0016). This is acceptable
  only because the papers are public and no patient data enters the system (no patient
  data, ADR-0003).

## Alternatives Considered

### A Flash model as the judge

Pros:
- A stronger model.

Cons:
- 20 calls a day. One full run of 65 answers would take 4 days.

### Paid billing

Pros:
- No daily limit problem.

Cons:
- Not needed for this volume.

### Several answers per judge call

Pros:
- Fewer calls.

Cons:
- One verdict can influence the next.

### No judge, only Claude or the citation rule

Pros:
- No hosted service.

Cons:
- The citation rule reads no paper text. Claude ratings of every full run are not a
  repeatable command.

## Consequences

Positive:
- Stored verdicts make every comparison reproducible without new model calls.
- A stopped judge pass resumes, and a changed rubric is visible through the hash.

Negative:
- Every quality number rests on one language model checked against another.
- "Relevant" is judged more generously than Claude judges it.

## Follow-up

- Owner: decide whether copied paper text in answers and judge texts is allowed.
- A human spot check of a few verdicts.
- The Flash cross-check of the 40 sample (about 2 days of quota).
