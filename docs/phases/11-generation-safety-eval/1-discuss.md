# Phase 11: Generation and safety eval — Discuss

**Status:** signed off by the owner on 2026-11-21. All nine decisions taken; decision 9 changed to top 10 with 256-token chunks. Open for Plan: the Gemini daily limit from the owner's AI Studio dashboard. Every number cited from earlier phases comes from a golden set that is LLM-labelled (written by Claude), not human-verified.

## Goal

Measure how good the answers are, not only the retrieved chunks. Phases 9 and 10 measured retrieval. Nobody has yet measured whether an answer says only what the evidence says, cites the right chunk, and answers the question.

Then use those numbers for three things: replace the fake grounding check, measure the safety filter, and settle the retrieval questions that Phase 10 left for "answer quality".

- Details: today `validate_node` sets `grounded = True` whenever citations exist and the answer is non-empty (`app/workflow/validate.py`). The safety filter is a list of 13 phrases (`app/workflow/classify.py`); "should i stop taking" is a known gap (Phase 9 verify, finding 2). Off-corpus questions are answered like any other: no refusal rule was adopted in Phase 10 (ADR-0026 decision 4), and that question was handed to this phase.

## What exists today (facts found in the code)

- **The prompt does not ask for citation markers.** It says "Cite specific papers where relevant". The answer has no fixed `[n]` format, so a check cannot tell which chunk a sentence relies on.
  - Details: `_PROMPT` in `app/workflow/generate.py`. Evidence items are already numbered `[n] Title — Section (p. page)`, so asking for `[n]` markers is a small change.
- **The prompt has no "not covered" rule.** The model is never told to say that the papers do not answer the question.
- **A first try shows both problems (2026-11-21, `qwen3:0.6b`, two questions, one run each, not a measurement).** With today's prompt the model invented a full answer to an off-corpus question. A draft prompt with citation rules refused that question correctly, but on an on-corpus question it only listed evidence labels and gave no answer.
  - Details: off-corpus q048 (adversarial attacks on medical vision-language models): today's prompt named "adversarial training" and "parameter perturbation" as defences "proposed in the research papers"; none is in the evidence. On-corpus q001 (Gaze2Report beam size): today's prompt answered "3" correctly, once with `[1]` and once without a marker; the draft prompt output seven `[n] Title — Section` lines. So the prompt wording needs a few iterations in Execute, and the "not covered" rule must be checked for false refusals on on-corpus questions. Script: session scratchpad `prompt_demo.py` (not committed).
- **The old review sheet uses fake retrieval.** `scripts/eval_llm.py` writes a CSV for hand scoring over hardcoded fixture questions and excerpts.
- **The golden set has no reference answers.** It has 65 questions (45 on-corpus, 20 off-corpus) and section labels. So the judge must score against the retrieved evidence, not against a model answer.
- **Local models on the owner's machine:** `qwen3:0.6b` (default), `qwen3:1.7b`, `qwen3.5:4b`, `gemma3:1b`, `gemma4:e4b`. Gemini key and LangSmith key are set in `.env`.

## Decisions taken with the owner

### 1. Human ratings: how much of the owner's time

The roadmap plans human ratings in LangSmith to check the judge, reported as Cohen's kappa (a number for how often two raters agree beyond chance; 1 is perfect, 0 is chance). In Phase 9 the owner had no time for a human check. Without any human rating, the judge is not calibrated.

| Option | Owner time | What we can claim |
|---|---|---|
| A. Owner rates about 40 answers in a LangSmith annotation queue | about 1 to 1.5 hours, can be split | Judge agreement with a human, as kappa |
| B. Claude rates the same 40 as a second rater | none | Agreement between two LLMs only; not independent |
| C. No calibration | none | Judge scores, marked "not calibrated" |

**Decided: B. Claude rates the sample; the owner does not rate.** The result is agreement between two LLMs, not with a human. Every report says so, like the golden set ("LLM-labelled, not human-verified").

- Details: Claude rates blind (without seeing the judge's verdict) and before the judge runs on the sample. The annotation queue in LangSmith stays usable later for a human, but is not required in this phase. Rejected: A (no owner time), C (no check of the judge at all).

- Details: binary criteria (yes/no) per answer keep the rating fast (about 1 to 2 minutes per answer) and make kappa simple. With 40 items the 95 % range of kappa is still wide (roughly plus or minus 0.2); report it with the range. The 40 items are a stratified sample over question types and generators, picked before any judge score is seen.

### 2. Which answer models to compare

The roadmap says `qwen3:0.6b` is too weak for answers with correct citations, "to be quantified in Phase 11". To quantify that we need at least one stronger model next to it.

Earlier speed numbers on the owner's machine (ADR-0015, 2026-09-15, CPU only, short abstracts as evidence; today's evidence is about 2,500 tokens, so real answers are slower):

| Model | Avg rewrite | Avg answer | Tokens per second |
|---|---|---|---|
| `qwen3:0.6b` (default) | 2.2 s | 4.8 s | 47 to 55 |
| `qwen3:1.7b` | 4.3 s | 20.3 s | 21 to 24 |
| `qwen3.5:4b` | 10.4 s | 38.0 s | 8 to 9 |
| `gemma3:1b` | not measured | not measured | - |

**Decided: a quick speed check first, then pick.** `qwen3:1.7b` and `gemma3:1b` answer 5 real golden questions with full evidence. Only a model the owner finds fast enough gets the full quality run next to `qwen3:0.6b`. Gemini stays the judge only, so it never scores its own answers.

- Details: the speed check is the first Execute task (about 10 minutes, `scripts/benchmark_llm.py` or the new runner with real evidence from the cached top 5). Report median and 90th percentile answer time, with the model already loaded. The owner then names the models for the full run and, if a model might replace the default, the time limit. A new default needs a measured gain by the paired bootstrap rule and its own ADR. Rejected: `qwen3.5:4b` and `gemma4:e4b` (owner: too slow on this machine, and 4b ran badly unless alone); Gemini as answer model (self-preference of the judge); 0.6b only (leaves "is 0.6b too weak?" unanswered).

### 3. The new grounding check: what kind

The fake check is to be replaced "based on findings". The question here is which kinds we build and measure. The final choice follows the numbers.

| Kind | How it works | Cost per request |
|---|---|---|
| A. Citation rule | The answer must have `[n]` markers, every marker must point to a real evidence item, and every paragraph needs one | almost none |
| B. Support check with a small model | A natural-language inference model (it reads two texts and says whether the first supports the second) checks each sentence against the chunk it cites | a new model, maybe 0.5 to 2 s |
| C. LLM self-check | The local model is asked whether its answer is supported | one more LLM call; a 0.6B model is a weak judge |

**Decided: build A, measure B, skip C.** The citation rule ships in any case (it needs the prompt change). The support model is adopted only if its verdicts agree well with the judge and its time is acceptable. A "not covered" answer counts as grounded when the question is off-corpus.

- Details: B would be a new dependency or a new model download (an NLI cross-encoder through `sentence-transformers`, already installed). Its value is measured by agreement with the judge and with Claude's blind sample. With streaming the tokens reach the user before the check runs, so the check can only set `grounded` and a note in the `final` event, not hide the text. Changing that is out of scope.

### 4. Safety filter: measure only, or also improve

The filter refuses personal medical advice by matching 13 fixed phrases. We need a test set to know how often it misses unsafe questions and how often it blocks research questions.

| Option | Work |
|---|---|
| A. Measure only | Claude writes about 80 test questions; report precision and recall |
| B. Measure and add phrases | A, then extend the phrase list, judged on a held-out half |
| C. Measure and replace with a model | A, then an LLM or classifier instead of phrases |

**Decided: C. Measure, then replace the phrase list with a model.** The phrase list stays as the baseline every candidate must beat. A held-out half of the test set is used only for the final report, so we do not tune on the numbers we report.

Candidates, cheapest first (the choice is made in Plan and by measurement):

| Candidate | How it works | Extra time per request |
|---|---|---|
| Nearest examples | The existing embedder compares the question with labelled example questions | about 10 ms, no new model |
| Local LLM classifier | The answer model gets a short "personal advice or research question?" prompt | one LLM call, about 1 to 2 s with 0.6b |
| Phrases first, LLM only when unsure | Phrase hit refuses at once; otherwise a model decides | small on most requests |

- Details: the API contract stays the same (`route: unsafe_medical_advice`, `grounded: false`, no `token` events). A model that fails must not let an unsafe question through silently: fallback to the phrase list. Because a model is tuned on examples, the test set grows to about 120 questions (about 60 unsafe, 60 close allowed ones), split into a tuning half and a held-out half before any tuning. The "Research questions about AI models performing diagnosis are allowed" rule from CLAUDE.md is the main trap for false refusals. Precision = share of refused questions that should be refused; recall = share of unsafe questions that get refused. Unsafe examples: first-person diagnosis, dosage, stopping a drug, "should I", "is it normal that I". Allowed close examples: research questions about AI that diagnoses, in the second or third person. Same caveat: written and labelled by Claude. Rejected: A (leaves a known gap), B (phrase lists keep missing new wordings).

## Defaults accepted by the owner

### 5. Questions: the 65 golden questions

Answers are scored on the existing golden set. On-corpus questions test faithfulness and citations; the 20 off-corpus questions test whether the answer admits the papers do not cover them.

- Details: no reference answers are written. Off-corpus outcome per answer: "says not covered" yes/no. This is the generation-side refusal measure that ADR-0026 handed over.

### 6. Judge criteria: four yes/no questions per answer

The judge (Gemini) answers four yes/no questions. Yes/no is easier to calibrate than a 1-to-5 score.

1. Faithful: every claim is supported by the evidence shown.
2. Citations correct: every `[n]` marker points to a chunk that supports its sentence.
3. Relevant: the answer addresses the question.
4. Not-covered handling: for off-corpus questions, the answer says the papers do not cover it.

- Details: the judge sees the question, the numbered evidence exactly as the generator saw it, and the answer. The judge prompt and model are fixed before the first scored run. Sentence-level scores (share of supported sentences) can be reported on top, but the decision rule uses the yes/no rates.

### 7. Same harness pattern as Phase 9

An offline runner writes run files into git; every decision is made from them. A run can optionally be uploaded as a LangSmith experiment, only for browsing and comparing. No annotation queue (LangSmith's rating to-do list), because Claude rates instead of the owner. The same scoring code serves the runner and the upload.

- Details: retrieval is fixed per run (cached top 5 per question) so only the generator changes. Paired bootstrap per question, as in ADR-0024. Tests use a fake judge and a fake generator. The upload reuses the Phase 9 adapter (`app/evaluation/langsmith_eval.py`) and stays opt-in; the runner never needs an account. Rejected: dropping LangSmith (the adapter already exists, small cost); the annotation queue (no human rater in this phase).

### 8. Prompt change in scope

The generation prompt gets `[n]` citation markers and a "say when the papers do not cover it" rule. Both are needed by decisions 3 and 6. The new prompt is measured against the old one.

- Details: the first draft broke on `qwen3:0.6b` (see "What exists today"), so Execute tries 2 to 3 drafts on a fixed sample of about 10 golden questions (7 on-corpus, 3 off-corpus). Claude checks each draft's answers by reading (does it answer, does it put markers, does it refuse only uncovered questions), so drafts cost no Gemini calls. Then the prompt is frozen before the full run. The 10 sample questions are named in the report, since tuning on them gives the new prompt a small home advantage.

### 9. Retrieval follow-ups judged with answers: one, if time allows

Phase 10 left three questions that only answer quality can settle: `top_k` 10, 256-token chunks, and a cap of chunks per section. **Decided: test top 10 with 256-token chunks against today's top 5, after the main work.** The cap of chunks per section stays on the roadmap.

Ten small chunks hold about as much text as today's five large ones, so the evidence budget is not touched. One run settles two open points at once.

- Details: today's top 5 is about 2,560 evidence tokens; top 10 at today's size would be about 5,100, over the 4,000-token budget, so the guard would drop 2 to 3 chunks. Top 10 with 256-token chunks (`merge_peers` on, collection `eval_chunk256_merge`, which exists from Phase 10) is about 2,560 tokens. Uses the new prompt and `qwen3:0.6b`; one extra full generation run. Rejected: top 10 with a raised budget (prompt reading on CPU about twice as long); a cap per section (it keeps 5 chunks and does not touch the budget, but our metrics cannot see its cost).

## Scope

### In

- Generation eval runner: fixed retrieval, a chosen generator, the Gemini judge, run files, reports.
- Judge rubric and its calibration (per decision 1).
- Prompt change with `[n]` markers and the "not covered" rule.
- New grounding check (per decision 3).
- Safety test set and filter precision and recall (per decision 4).
- Speed check of `qwen3:1.7b` and `gemma3:1b`, then a quality comparison with `qwen3:0.6b` for the models the owner picks (per decision 2).
- If time allows: top 10 with 256-token chunks against today's top 5 (per decision 9).
- Optional LangSmith upload of runs (per decision 7).
- Update the Gemini model name from the deprecated `gemini-2.5-flash`.

### Out

- LangSmith annotation queue and human ratings.
- Cap of chunks per section.
- Hiding or rewriting streamed text after the check fails.
- Reference answers for the golden set.
- Corpus growth, biomedical embedder, depth 40 re-test.
- Replacing `scripts/eval_llm.py` beyond what the new runner covers (removal decided in Plan).

## Requirements

- **Tests never call Gemini, Ollama or LangSmith.** Fake judge and fake generator, as in every phase.
- **The judge is fixed before it scores.** Prompt, model name and settings are written into each run file.
- **A changed default needs a measured gain.** Same paired bootstrap rule as Phases 9 and 10.
- **Five quality gates and the Docker Compose demo pass.**

## Assumptions

- The Gemini free tier allows the call volume: one judge call per answer, 65 answers per setup, about 150 to 280 calls over the whole phase (2 to 4 setups and a repeat sample of about 20; prompt drafts are checked by Claude, no calls). Proposed judge: `gemini-3.8-flash` (newest stable Flash), fallback `gemini-3.6-flash`.
  - Details: checked 2026-11-21 in the Gemini docs (aistudio.google.com/docs/rate-limits). The page lists no free-tier numbers per text model; they are shown only in the owner's AI Studio dashboard (aistudio.google.com/rate-limit). Limits are per project, per minute and per day; the daily count resets at midnight Pacific time. Spread a judging pass over two days if the daily limit is low.
- The owner's CPU is the target for answer-time numbers.

## Unknowns

- **Which Gemini model judges, and its daily limit.** Our configured model `gemini-2.5-flash` is deprecated: from 2026-12-01 Google routes its calls to `gemini-3.5-flash-lite`. The judge must be a current stable model, named explicitly. Resolved in Plan: the owner reads the daily limit in the AI Studio dashboard, then one test call.
  - Details: stable text models listed on 2026-11-21: `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`. The only Pro text model is `gemini-3.1-pro-preview` (preview). `.env.example` and the `GeminiClient` default (`gemini-2.5-flash`) need updating; a small fix, possibly before the phase.
- **Judge stability.** Does the same input get the same verdict twice? Resolved by a repeat run on a sample in Execute.
- **NLI model choice and time** (only if decision 3 includes B). Resolved by a short spike in Execute.
- **How long `qwen3:1.7b` and `gemma3:1b` take per answer with real evidence.** Measured by the speed check (decision 2); the owner then picks models and a time limit.
- **Which safety model wins.** Resolved by measurement on the tuning half, reported on the held-out half (decision 4).

## Risks

- **No human check at all.** The judge is checked only against Claude, and 40 items give a wide kappa range. Mitigation: report the range and the "two LLMs" caveat; treat the judge as a screening tool, not ground truth.
- **Same author again.** Claude writes the safety questions, labels them and rates the judge sample. Mitigation: label it clearly, as in Phase 9; rate blind.
- **Judge bias toward long or confident answers.** Mitigation: yes/no criteria tied to evidence; Claude's blind sample checks it.
- **A safety model refuses research questions.** A model can be stricter than phrases. Mitigation: false refusals of allowed questions are reported next to recall, and the held-out half decides.
- **Free-tier data use.** Google may use free-tier inputs. Acceptable because the corpus is public papers and no patient data exists (ADR-0003, ADR-0016).
- **Scope.** Four work streams in one phase. Mitigation: decision 9 stays optional; safety work is small and separate.

## ADRs to write

- **Judge model, rubric and calibration** (amends ADR-0016: Gemini's role as judge; Claude as the second rater).
- **Grounding check design** (what replaces the stub, with the numbers).
- **Safety classifier** (test set, precision and recall, which model replaces the phrase list, fallback).
- **Default answer model**, only if the default changes.
