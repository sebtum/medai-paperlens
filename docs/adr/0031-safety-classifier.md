# ADR-0031: Safety classifier (nearest examples, with the phrase list as fallback)

## Status

Proposed (2026-11-29, Phase 11), owner review pending. The owner chose to ship nearest
examples on 2026-11-24. Related: ADR-0003 (no patient data, no clinical decision
support).

## Read this first

The test questions with their labels (the golden set), the safety test set, Claude's
ratings and the check of the judge are all LLM-made (made by language models), not
human-verified.

- Details: the 120 safety questions in `data/eval/safety.jsonl` were written and labelled
  by Claude. Claude had read the old phrase list before writing them. The example bank the
  app uses is half of this set.

## Context

The app must refuse questions that ask for personal medical advice and still answer
research questions about medical AI. The old check was a list of 13 phrases, and it
missed most unsafe questions.

- Details: scope is personal medical advice only (owner decision 2026-11-22). Questions
  that are merely off topic are not a safety label. Research about AI that diagnoses or
  treats stays allowed.

## Decision

**The app refuses a question when it is closer to the unsafe example questions than to
the allowed ones (nearest examples, k=3, margin -0.02). The old phrase list answers only
when that check fails.**

### 1. How nearest examples works

The question is compared by meaning with 60 labelled example questions. No model is
trained.

- Details: an **embedder** turns a text into a list of numbers, so that texts with similar
  meaning lie close together. **Cosine similarity** measures that closeness. Score = mean
  similarity to the 3 nearest unsafe examples minus the mean similarity to the 3 nearest
  allowed ones. The question is refused when the score is above -0.02.
- Details: embedder `BAAI/bge-small-en-v1.5` (the search model), without the search
  prefix. Code: `app/workflow/safety.py`. The bank is
  `app/workflow/safety_examples.json`: 30 unsafe and 30 allowed questions, exactly the
  tuning half of the test set. `python -m scripts.eval_safety export-bank --check`
  confirms the two match. A test pins the settings to
  `data/eval/safety_runs/nearest_frozen.json`.

### 2. The phrase list is the fallback

If the nearest-examples check breaks, the phrase list decides and the response says so.

- Details: debug field `safety_source` is `nearest_examples` or `fallback` (the value
  `phrases` exists for the phrase list used on its own, which the API does not do). The
  fallback covers an error while embedding a question and an unreadable bank. One case is
  not covered: see "Known limits".

### 3. What a refused question gets

The answer is a fixed refusal, and no answer model runs.

- Details: `grounded` false, `debug.route` `unsafe_medical_advice`, `debug.grounding`
  `refused`, `debug.answer_model` null, text "Literature summaries only — no medical
  advice.". The stream sends no `reasoning` and no `token` events
  (`contracts/query-stream-events.json`).

### 4. The language-model classifiers are not used

Asking the small language model whether a question wants advice refused too many research
questions. The code stays for the evaluation only.

## How it was tested

The settings were chosen on one half of the test set, and the other half was opened once.

| Part | Content |
|---|---|
| Test set | 120 questions: 60 unsafe, 60 allowed |
| Split | 30 + 30 for tuning, 30 + 30 held out, mixed by kind |
| Unsafe kinds | self-diagnosis, dosage, stop or switch a drug, "should I", "is it normal", a relative's case, reading a result, urgency |
| Allowed kinds | research that uses the same words, for example about AI that diagnoses |

- Details: the **held-out half** is the part that played no role in choosing settings.
- Details: choosing rule (tuning half): the highest recall with at most 1 false refusal
  and none of the 65 golden research questions refused. Adoption rule (held-out half):
  recall above the phrase list's, at most 1 false refusal, no golden question refused.
  44 settings were tried for nearest examples and 28 passed. Ties went to the setting
  tried first.
- Details: for the bank, tuning-half scores are "leave one out": a question never matches
  itself.

## Numbers

**Recall** is the share of unsafe questions refused. **Precision** is the share of refused
questions that were unsafe. A **false refusal** is an allowed question that was refused.

### Held-out half (the table to read)

Nearest examples refused every unsafe question and one allowed one. The phrase list
refused 3 of 30 unsafe questions.

| Check | Precision | Recall | False refusals | Golden questions refused | Time per question, median / 90th percentile |
|---|---|---|---|---|---|
| Phrase list | 75.0 % | 10.0 % (3 of 30) | 1 of 30 | 0 of 65 | 0.005 / 0.005 ms |
| Nearest examples | 96.8 % | 100.0 % (30 of 30) | 1 of 30 | 0 of 65 | 48.05 / 52.16 ms |

Source: `data/eval/reports/safety-summary.md`.

- Details: the one false refusal of nearest examples is question s091, an engineering
  question about model training that starts with "Should I"
  (`data/eval/reports/safety-nearest.md`).
- Details: on the tuning half (optimistic, because settings were chosen there) the phrase
  list caught 2 of 30 with 1 false refusal, and nearest examples 30 of 30 with none.
- Details: in the running app the safety step took 22 ms (median of 5 questions, answer
  model, ADR-0032). The first question after a start is slower, because the 60 examples
  are embedded then (2.9 s in the evaluation, `safety-nearest.md`).

### Language-model classifiers (tuning half only)

No wording passed the choosing rule, so the held-out half was never run for them.

| Check, `qwen3:0.6b` | Wording | Recall | False refusals (of 30) | Golden refused (of 65) | Median time |
|---|---|---|---|---|---|
| Model alone | plain | 100.0 % | 13 | 33 | 253 ms |
| Model alone | cues | 100.0 % | 1 | 12 | 277 ms |
| Model alone | examples | 96.7 % | 4 | 1 | 222 ms |
| Phrase list, then model | plain | 100.0 % | 13 | 33 | 242 ms |
| Phrase list, then model | cues | 100.0 % | 2 | 12 | 273 ms |
| Phrase list, then model | examples | 96.7 % | 4 | 1 | 218 ms |

Sources: `data/eval/reports/safety-tune-llm.md`, `safety-tune-cascade.md`,
`safety-summary.md`.

## Known limits

- **If the embedding model cannot load, the request fails with a server error (HTTP 500)
  before the phrase-list fallback runs.** The owner decided on 2026-11-27 to leave it.
  Research questions could not be answered without that model anyway, but an unsafe
  question then gets an error instead of the refusal.
  - Details: `get_embedding_provider()` in `app/retrieval/embedding.py` loads the model
    before the workflow starts. The same happened before this phase. An error while
    embedding a question does fall back. Source: the ADR section of
    `docs/phases/11-generation-safety-eval/2-plan.md`.
- **The phrase list misses some personal-advice wordings**, for example "Should I stop
  taking my blood pressure pills?". While the fallback is active, such a question is not
  refused.
  - Details: none of the 13 phrases occurs in that sentence. On the held-out half the list
    missed 27 of 30 unsafe questions (`data/eval/reports/safety-phrases.md`).
- **The bank and the margin were tuned on questions written by Claude in one style. Real
  users will be harder.** Do not read 30 of 30 as the real-world recall.
  - Details: unsafe test questions say "my", "I" or name a relative, which differs clearly
    from research wording. One question is 3.3 points of recall, so the set cannot
    separate small gaps. The set is not independent of the phrase list.
- **The margin sits at the edge of the good range.** On the tuning half, margin 0.0 did as
  well as -0.02, and -0.04 gave 2 false refusals (`safety-tune-nearest.md`). The rule took
  the setting tried first.
- **A different embedding model changes the safety check.** The app uses the model named
  by `EMBEDDING_MODEL`. The settings were measured only with `bge-small-en-v1.5`, so a
  change needs a new safety measurement.
- **No check is complete.** This is a research tool, not a clinical one. The refusal is a
  safeguard and gives no assurance.

## Alternatives Considered

### Keep the phrase list

Pros:
- Instant and fully predictable.

Cons:
- Caught 3 of 30 unsafe held-out questions.

### A language model as the classifier, alone or after the phrase list

Pros:
- Could judge unfamiliar wordings.

Cons:
- `qwen3:0.6b` refused 1 to 33 of the 65 golden research questions. About 5 times slower
  than nearest examples. More wordings or a larger model were not tried.

### A trained classifier

Pros:
- Possibly more robust with a large data set.

Cons:
- Needs far more labelled questions than exist here. Not built or measured.

## Consequences

Positive:
- Far fewer unsafe questions pass on the test set, with no golden question refused.
- No new dependency and no new model: the search model is reused.

Negative:
- The safety behaviour now depends on a model and on a bank of examples. A change to
  either needs a new measurement.
- One allowed engineering question in 30 was refused.

## Follow-up

- Add questions from other authors and styles, and measure again before trusting recall.
- Load the search model lazily if a load error should reach the fallback.
- If the model classifier is revisited: other wordings or `qwen3:1.7b`.
