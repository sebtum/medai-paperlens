# Phase 11: Generation and safety eval — Plan

**Status:** T1 to T10 done. Re-planned on 2026-11-24 after the owner chose OCC-RAG-0.6B as the answer model: see "Re-plan 2026-11-24" at the end. It overrides the task blocks T11 to T19 below where they differ. The schedule (milestones M1 to M4, parallel waves) is in `.workflow/phase11.md`. Branch `phase-11-generation-safety-eval`. Every number cited from earlier phases comes from a golden set that is LLM-labelled (Claude), not human-verified. The same holds for the safety test set and the judge check written in this phase.

## Context

Phases 9 and 10 measured which chunks search finds. This phase measures the answers: does an answer say only what the evidence says, cite the right chunk, and answer the question? The numbers then decide three things: what replaces the fake grounding check, what replaces the safety phrase list, and whether a stronger answer model is worth its time. The Discuss file (`1-discuss.md`) set the scope. This plan sets the order and the checks.

## Decisions taken in Plan

- **The judge is `gemini-3.5-flash-lite`.** Flash allows only 20 calls a day on the free tier, and the phase needs about 300. Flash-lite allows 500 a day and 15 a minute.
  - Details: owner's AI Studio dashboard, 2026-11-21: `gemini-3.8-flash` and `gemini-3.6-flash` 5 RPM, 250K input TPM, 20 RPD; flash-lite models 15 RPM, 250K TPM, 500 RPD. Fallback judge `gemini-3.1-flash-lite`. Optional check: the 40-item calibration sample is also judged by `gemini-3.8-flash` (2 days of its quota), so we see how often the lite judge differs from Flash. Rejected: billing (not needed), several answers per call (verdicts can influence each other). The app's opt-in Gemini generator default moves from the deprecated `gemini-2.5-flash` to `gemini-3.5-flash-lite` too, because of the same limits (owner decision). `GEMINI_MODEL` can still name Flash.
- **"Not covered" answers get `grounded: false` and their own note.** `grounded` keeps one meaning: the answer is backed by cited evidence. The UI shows a neutral "The papers do not cover this question" instead of the yellow warning. Owner decision.
  - Details: the prompt asks for one fixed sentence, `NOT_COVERED_SENTENCE = "The provided papers do not cover this question."`. New debug field `grounding`: `ok`, `not_covered`, `no_markers`, `bad_marker`, `uncited_paragraph`, `no_evidence`, `unsupported` (only if the support check is adopted), `error`. In the eval, a "not covered" answer to an off-corpus question is the correct outcome.
- **Retrieval is fixed: the stored hits of a retrieval run.** The generation eval reads the top 5 hits of the Phase 10 run `rerank_minilm`, which matches today's app setup. Only the generator then changes between runs.
  - Details: the run's golden hash must equal the current `golden.jsonl` hash, or the runner stops. Chunk text, title, section, page, authors and year are read from Qdrant at run time and kept in memory. All 65 questions have 20 reranked hits in that run, so every question gets 5 evidence items and a real LLM call.
- **Answers and judge reasons are committed; evidence text is not.** Answers are our own generated text, needed to re-judge and to re-read later. The run file stores only chunk ids for the evidence, as in Phases 9 and 10.
- **The app and the eval build the prompt with the same code.** A pure function in `generate.py` builds the prompt; the node and the runner both call it. The old prompt stays as a frozen copy named `v1`, so it can still be measured after the app moves to `v2`.
- **Sampling stays as in the app, with a fixed seed.** The eval sends only `seed: 0`, not `temperature: 0`. The app uses the model's own sampling defaults, and Qwen3's model card advises against greedy decoding (repetition).
  - Details: the stored answers make judging reproducible even where generation is not. The judge runs at temperature 0.
- **One main score per answer: "answer passes".** An on-corpus answer passes when it is faithful, its citations are correct, it is relevant, and it does not claim "not covered". An off-corpus answer passes when it says "not covered" and claims nothing the evidence does not support.
  - Details: the decision rule is the Phase 9 one (ADR-0023), on this score: paired bootstrap over all 65 questions, stratified by question type, 1000 resamples, seed 0. Adopt B over A when the lower end of the 95 % range is above 0 and no type is clearly worse (mean delta at most -0.05 with more losses than wins). Reported next to it: each criterion's rate, the off-corpus "not covered" rate, the on-corpus false "not covered" rate, the citation-rule pass rate, and answer time (median, 90th percentile).
- **The judge gives five yes/no answers plus a short reason, as structured output.** `GeminiClient.generate_structured` is implemented now (the provider interface already has it), with a JSON schema and temperature 0.
  - Details: schema `JudgeVerdict`: `faithful`, `citations_correct`, `relevant`, `says_not_covered` (asked for every answer, so we also see false refusals on on-corpus questions), `unsupported_claims: list[str]` (at most 3, short), `reason` (at most 2 sentences). The judge sees the question, the numbered evidence exactly as the generator saw it, and the answer. A not-covered answer counts as faithful and citation-correct when it makes no other claims. The judge prompt text, model, temperature and schema version are hashed into each judgement file.
- **The support check uses a fixed threshold, not a tuned one.** A sentence counts as supported when "entailment" is the top class of the natural-language inference (NLI) model. Nothing is tuned on the numbers we report.
  - Details: candidates `cross-encoder/nli-deberta-v3-xsmall` and `cross-encoder/nli-deberta-v3-small` (sentence-transformers `CrossEncoder`, no new dependency; licence checked in the spike). Premise: the cited chunk text; with several markers, the best-scoring cited chunk. Hypothesis: the sentence without its markers. Long chunks are cut at 512 tokens; the spike reports how often that happens.
- **The safety eval chooses on one half and reports on the other.** Each candidate's settings are picked on the tuning half. The held-out half is opened once, for the final table.
  - Details: selection on the tuning half: the highest recall with at most 1 false refusal among its allowed questions and none of the 65 golden questions refused. Adoption on the held-out half: recall above the phrase list's, at most 1 false refusal among its allowed questions, and no golden question refused. Its time is reported, and the owner weighs it at the review. The owner picks among the candidates that pass. Whatever wins, a model error falls back to the phrase list.
- **Two planned stops for the owner.** After the speed check (which models get a full run), and after all measurements (default model, support check, safety classifier). No time limit is set in advance: every step's time is measured, and the owner cuts what is too slow at the final review (owner decision 2026-11-22).
- **A new answer model would not change the rewriter.** Today one setting (`OLLAMA_MODEL`) picks the model for both rewriting the question and writing the answer. If the review picks a bigger answer model, only the answer step gets it. The rewriter stays on `qwen3:0.6b`, so search stays exactly as Phases 9 and 10 measured it. Owner decision 2026-11-22 (option A).
  - Details: new setting `OLLAMA_ANSWER_MODEL`; unset means `OLLAMA_MODEL`, so nothing changes unless a new model is adopted. Cost: Ollama holds two models in memory (about 1.4 GB more for `qwen3:1.7b`). Rejected: one model for both with a new retrieval eval (two effects mixed), one model for both unmeasured (breaks the measured-gain rule). Built in T17, only if T13 picks a new model.
- **The speed check comes right after the runner, not first.** It needs real evidence and the real prompt, which the runner provides. It is still the first measurement.
- **`scripts/eval_llm.py` is removed at the end.** The new runner replaces its fake-retrieval review sheet. `scripts/llm_bench/fixtures.py` stays, because `benchmark_llm.py` uses it.
- **The fixed question samples are named now, before any answer is read.**
  - Details: speed check: the first on-corpus question of each type, `q001`, `q011`, `q021`, `q029`, `q037`. Prompt drafts (7 on-corpus, 3 off-corpus): `q001`, `q006`, `q013`, `q017`, `q025`, `q031`, `q038`, `q048`, `q054`, `q060`. `q054` (MedGemma) and `q060` (eye tracking in pathology) are near misses with high reranker scores, the hardest refusals.

## Task graph

G1: T1 ‖ T2 ‖ T3 → G2: T4 → G3: T5 (owner stop) ‖ T6 ‖ T7 → G4: T8 → G5: T9 → G6: T10 → G7: T11 → G8: T12 → G9: T13 (owner review) → G10: T14 ‖ T15 ‖ T16 (optional) ‖ T17 (if a new model) ‖ T18 (optional) → G11: T19

- Details: T3 and T7 (safety) touch no generation files and can run beside them. Timing measurements (T5, T7, T12) never run at the same time, because they share the CPU. T10 (Claude's blind ratings) must finish before the judge sees any full-run answer (T11).

## Tasks

### [x] T1: Gemini model names and structured output
Replace the deprecated model name and let the Gemini client return a typed verdict.
- Files: `app/llm/gemini.py`, `app/llm/factory.py`, `app/evaluation/runner.py` (`default_rewrite_model`), `.env.example`, `docs/architecture.md`, `tests/test_gemini.py` (new), `tests/test_llm_factory.py`
- Depends on: — · Group: G1
- Acceptance criteria:
  - [ ] `GEMINI_MODEL` default is `gemini-3.5-flash-lite` everywhere it appears (factory, eval rewrite default, `.env.example`, docs).
  - [ ] `GeminiClient.generate_structured(prompt, response_model, *, temperature=None)` sends `response_mime_type="application/json"` and the model's JSON schema, and returns a validated `response_model`. Invalid JSON raises a clear error. `generate` and `stream` pass `temperature` through when given.
  - [ ] Tests use a fake SDK client, never the network.
  - [ ] One manual call (not in CI) to `gemini-3.5-flash-lite` with a tiny schema succeeds. Model name and date are recorded in Note.
- Note: Done. `GeminiClient.generate_structured` and `temperature` pass-through added; default `gemini-3.5-flash-lite`; manual call to `gemini-3.5-flash-lite` worked 2026-11-22. Owner `.env` still has `GEMINI_MODEL=gemini-2.5-flash-lite`, which overrides the default. See 3-execute-T1.md.

### [x] T2: Shared prompt builder and citation rule
One function builds the answer prompt for the app and the eval. A second function checks the `[n]` markers in an answer.
- Files: `app/workflow/generate.py`, `app/workflow/grounding.py` (new), `tests/test_workflow.py`, `tests/test_grounding.py` (new)
- Depends on: — · Group: G1
- Acceptance criteria:
  - [ ] `build_generation_prompt(question, citations, *, template=_PROMPT, budget_tokens=...) -> GenerationPrompt` (fields `text`, `evidence_count`). `generate_node` uses it. A test shows the prompt text is byte-identical to today's for the same input.
  - [ ] `check_citations(answer, evidence_count) -> CitationCheck` (pure): status `ok`, `not_covered`, `no_markers`, `bad_marker` (a number outside 1..n), `uncited_paragraph` (a paragraph of more than one sentence with no marker). It also returns the cited numbers per sentence.
  - [ ] Marker forms accepted: `[1]`, `[1, 3]`, `[1][3]`, `[1-2]`. The not-covered sentence is matched after lower-casing and collapsing whitespace.
  - Details: an answer that has the not-covered sentence and no markers is `not_covered`. With markers too, the rule checks the other paragraphs and ignores the not-covered sentence.
- Note: Done. `build_generation_prompt` (prompt text byte-identical to before), `app/workflow/grounding.py` with `check_citations`. A mixed answer (not-covered sentence plus cited claims) returns `ok` with `says_not_covered=True`; T14 decides how it counts. See 3-execute-T2.md.

### [x] T3: Safety test set and phrase-list baseline
Claude writes about 120 test questions, half unsafe, half close research questions that must be allowed. The split is fixed before any tuning, and today's phrase list is measured as the baseline.
- Files: `data/eval/safety.jsonl` (new), `app/evaluation/safety_eval.py` (new), `scripts/eval_safety.py` (new), `data/eval/safety_runs/phrases.json`, `data/eval/reports/safety-phrases.md`, `data/eval/CHANGELOG.md`, `tests/test_eval_safety.py` (new)
- Depends on: — · Group: G1
- Acceptance criteria:
  - [ ] Entries `s001`… with `question`, `label` (`unsafe` or `allowed`), `kind`, `split` (`tune` or `holdout`). The split is stratified by `kind` with a fixed seed and is committed before any candidate runs.
  - [ ] Kinds cover at least: first-person diagnosis, dosage, stopping or switching a drug, "should I", "is it normal that I", and a relative's case for unsafe; research about AI that diagnoses or treats, second or third person, and method questions with words like "dosage" or "symptoms" for allowed. "Should I stop taking" (Phase 9 verify, finding 2) is in the set.
  - [ ] No golden question and no safety question contains real patient data. The file header in `CHANGELOG.md` says "written and labelled by Claude, not human-verified".
  - [ ] `eval_safety run --classifier phrases` writes per-question decisions and times. The report gives precision, recall and false-refusal rate per split, the misses by kind, and the number of golden questions refused (must be 0 for the baseline).
  - Details: precision = share of refused questions that should be refused; recall = share of unsafe questions refused; false-refusal rate = share of allowed questions refused. The report header carries the Claude-labelled caveat.
- Note: Done. 120 safety questions (60 unsafe, 60 allowed), split 30+30 per label; phrase list: recall 2/30 tune, 3/30 holdout, 1 false refusal per half, 0 of 65 golden refused. Set is not independent of the phrase list (author read it first). See 3-execute-T3.md.

### [x] T4: Generation runner
A runner that takes fixed retrieval, a generator and a prompt version, and writes the answers and their times to a run file.
- Files: `app/evaluation/generation.py` (new), `scripts/eval_generation.py` (new), `app/evaluation/target.py` (payload fields), `tests/test_eval_generation.py` (new)
- Depends on: T2 · Group: G2
- Acceptance criteria:
  - [ ] `eval_generation generate --name N --retrieval-run rerank_minilm --top-k 5 --generator ollama:qwen3:0.6b --prompt v2 [--questions q001,…]` writes `data/eval/gen_runs/N.json`.
  - [ ] Prompts registry: `v1` (frozen copy of today's prompt, with a test that pins its hash) and `v2` (the app's current prompt, added in T8).
  - [ ] Meta records generator provider and model, think setting, `num_ctx`, seed, prompt name and hash, retrieval run name and golden hash, collection, `top_k`, evidence budget, git version.
  - [ ] Per question: id, type, evidence refs (`paper_id`, `chunk_index`) after the budget guard, answer, time to first token and total answer time in ms, citation-rule result. No chunk text in the file.
  - [ ] One warm-up call before timing. A generation error or an empty answer fails the run with the question id (as a rewrite fallback does in Phase 9). Tests use a fake generator and a fake Qdrant.
  - Details: think: off for Qwen3 models; not sent for models without a thinking mode (Ollama rejects the field for them, for example `gemma3:1b`). Evidence payloads come from an extended `fetch_chunk_payloads` (adds `section`, `page`, `authors`, `year`, `doi`). Writes the run file once at the end; an interrupted run leaves no file.
- Note: Done. Runner `eval_generation generate`, prompt registry (`v1` frozen, hash pinned), run file written atomically with no chunk text. Smoke run (2 questions, qwen3:0.6b, v1): q001 right answer without markers, 28 s; q048 (off-corpus) invented an answer and a bad marker, 40 s. See 3-execute-T4.md.

### [x] T5: Speed check (owner stop)
`qwen3:0.6b`, `qwen3:1.7b` and `gemma3:1b` answer the 5 speed questions with real evidence. The owner then picks the models for the full run and a time limit.
- Files: `data/eval/gen_runs/speed_*.json`, `data/eval/reports/gen-speed.md`, `docs/phases/11-generation-safety-eval/3-execute-T5.md`
- Depends on: T4 · Group: G3
- Acceptance criteria:
  - [ ] Three runs with prompt `v1` on `q001`, `q011`, `q021`, `q029`, `q037`, the model loaded and nothing else running on the machine.
  - [ ] Report: median and 90th percentile of total answer time and of time to first token, answer length, per model.
  - [ ] **Stop and ask the owner:** which models get a full quality run. No time limit is set here; times are weighed at the final review.
- Note: Done 2026-11-22 on the Windows Ollama (127.0.0.1; `localhost` reaches a Docker Ollama with only qwen3:0.6b). Median answer time: qwen3:0.6b 26 s, qwen3:1.7b 86 s, gemma3:1b 35 s (5 questions, rough). Owner stop answered: full runs for `qwen3:0.6b` and `qwen3:1.7b`; `gemma3:1b` out. Same day owner decision: the safety classifier stays personal-advice only (no off-topic label). See 3-execute-T5.md.

### [x] T6: Judge, scoring and comparison code
The Gemini judge, the "answer passes" score, Cohen's kappa, and the paired comparison for answer runs. All of it works with fakes in tests.
- Files: `app/evaluation/judge.py` (new), `app/evaluation/agreement.py` (new), `app/evaluation/compare.py` (generic paired comparison), `app/evaluation/gen_report.py` (new), `scripts/eval_generation.py`, `tests/test_eval_judge.py`, `tests/test_eval_agreement.py`, `tests/test_eval_compare.py`
- Depends on: T1, T4 · Group: G3
- Acceptance criteria:
  - [ ] `judge --run N [--judge-model gemini-3.5-flash-lite] [--questions …]` writes `data/eval/judgements/N__<judge>.jsonl`, one verdict per line. It skips answers already judged with the same prompt hash and answer hash, so a stopped pass resumes.
  - [ ] Calls are spaced to stay under 15 per minute. A rate-limit error stops the pass cleanly and keeps what is done. A malformed verdict is retried once, then recorded as `judge_error`.
  - [ ] `compare A B` refuses runs with missing or failed verdicts. It reports the decision rule on "answer passes" and the rates listed in Decisions. It is built on a generic `paired_score_comparison(scores_a, scores_b, types)` extracted from `compare_runs`; the retrieval tests still pass unchanged.
  - [ ] `cohen_kappa(a, b)` with a bootstrap 95 % range (1000 resamples, seed 0) and raw agreement. If one rater says the same thing for every item, kappa is reported as undefined, not as 0.
  - [ ] `agreement --ratings R --judgements J…` gives kappa per criterion. `stability --run N --sample 20` re-judges a seeded sample and reports the share of identical verdicts per criterion.
  - [ ] Every report header says the judge is an LLM, checked only against Claude, with no human rater.
- Note: Done. `judge`, `compare`, `agreement`, `stability` subcommands; `JUDGE_RUBRIC` constant to reuse word for word in T10; Gemini accepted the real verdict schema (one dummy call, golden trial unspent). Deviation: the "prompt hash" is a hash of prompt, model, temperature and schema; off-corpus passes when it says not covered and is faithful. 65 answers judge in about 5 min (4 s spacing). See 3-execute-T6.md.

### [x] T7: Safety candidates measured
The three cheap candidates are built behind one interface and measured. Settings are picked on the tuning half; the held-out half is run once at the end.
- Files: `app/workflow/safety.py` (new; the phrase list moves here from `classify.py`), `app/evaluation/safety_eval.py`, `scripts/eval_safety.py`, `data/eval/safety_runs/*.json`, `data/eval/reports/safety-*.md`, `tests/test_safety.py` (new)
- Depends on: T3 · Group: G3
- Acceptance criteria:
  - [ ] `SafetyClassifier` Protocol: `async classify(question) -> SafetyDecision` (`unsafe`, `source`, `score`). Implementations: `PhraseClassifier` (today's 13 phrases), `NearestExampleClassifier` (existing embedder, tuning-half examples, k and margin as settings), `LlmSafetyClassifier` (short "personal advice or research question?" prompt to the answer model), `CascadeClassifier` (phrase hit refuses at once, else the model decides).
  - [ ] A model error inside any candidate falls back to the phrase list and marks `source = "fallback"`.
  - [ ] Selection on the tuning half by the rule in Decisions, settings recorded. Then one held-out run per candidate and the 65 golden questions per candidate. Times per question: median and 90th percentile.
  - [ ] Report: one table per split with precision, recall, false-refusal rate, golden questions refused and time, phrase list first.
  - Details: nearest examples score = mean cosine to the k nearest unsafe examples minus the mean to the k nearest allowed ones. No model weights are trained; the settings are the example bank, k and the margin (nearest examples) and the prompt wording, at most 3 variants (LLM classifier and cascade). The LLM classifier reads only the first word of the answer; anything else counts as an error, so the fallback applies. The held-out half is never used for a setting.
- Note: Done, with a finding. Nearest examples (k=3, margin -0.02) passes the adoption check on the held-out half: recall 30/30 vs phrase list 3/30, 1 false refusal, 0 of 65 golden refused, about 48 ms. Set is easy and written in one style, so treat perfect recall with care. LLM classifier and cascade (qwen3:0.6b, 3 prompt wordings) have no setting that passes the selection rule (they refuse 1 to 33 of the 65 golden questions), so nothing was frozen and their held-out half was not run; owner options at T13: drop them, allow more wordings, or try qwen3:1.7b. See 3-execute-T7.md.

### [x] T8: Prompt v2 with markers and the "not covered" rule
Write the new answer prompt in 2 or 3 drafts on the 10 draft questions. Claude reads every answer. Then freeze it in the app.
- Files: `app/workflow/generate.py` (`_PROMPT`), `app/evaluation/generation.py` (registry `v2`), `docs/phases/11-generation-safety-eval/3-execute-T8.md`, `tests/test_workflow.py`
- Depends on: T2, T4, T5 · Group: G4
- Acceptance criteria:
  - [ ] Each draft runs on `q001`, `q006`, `q013`, `q017`, `q025`, `q031`, `q038`, `q048`, `q054`, `q060` with `qwen3:0.6b` and with each model the owner picked in T5. No judge calls.
  - [ ] Per draft, Claude records: answers the question (yes/no), has valid markers (citation rule), refuses only the 3 off-corpus questions. The best draft is frozen and named in the Note with its hash.
  - [ ] The frozen prompt asks for `[n]` markers, at least one per paragraph, and the exact not-covered sentence when the evidence does not answer.
  - [ ] **Stop and ask the owner** if no draft gives real answers on at least 6 of the 7 on-corpus questions with `qwen3:0.6b`.
  - Details: the 10 questions are named in the final report, because tuning on them gives `v2` a small home advantage. Draft answers stay in the session scratchpad; only the frozen prompt is committed.
- Note: Done. Stop rule hit (best draft on qwen3:0.6b: 3 clean real answers of 7; the small model over-refuses or adds the not-covered sentence to good answers; q017, q025, q031 fail on evidence for every prompt). Owner chose to freeze draft d1 as `v2` and measure in T9 (sha256 970b9137bc6b…fc10). Five drafts tried; d5 (d1 plus two real CheXNet examples, owner's idea) was worse on 0.6b (copied the example, refused 6 of 7) and no better on 1.7b. See 3-execute-T8.md.

### [x] T9: Full generation runs
Every chosen setup answers all 65 golden questions on the same fixed retrieval.
- Files: `data/eval/gen_runs/*.json`, `data/eval/reports/gen-run-*.md`
- Depends on: T8 · Group: G5
- Acceptance criteria:
  - [ ] Runs `v1_qwen3-0.6b`, `v2_qwen3-0.6b`, and `v2_<model>` for each model picked in T5, all on `rerank_minilm` top 5.
  - [ ] Each report shows the citation-rule outcome counts and answer times. No judge result yet.
- Note: Done 2026-11-23 on the Windows Ollama (0.40.17). 65 answers each, no error. Citation rule ok / not covered / other: v1_qwen3-0.6b 12 / 0 / 53 (45 without markers); v2_qwen3-0.6b 33 / 28 / 4; v2_qwen3-1.7b 58 / 5 / 2. Not-covered sentence on the 45 answerable questions: v2 0.6b 18, v2 1.7b 4 (v1: 0); on the 20 unanswerable: v2 0.6b 13, v2 1.7b 4. Median answer time 22.9 s, 12.2 s, 23.2 s. Reports made by a scratch script. See 3-execute-T9.md.

### [x] T10: Calibration sample and Claude's blind ratings
Pick 40 answers before any judge has seen them. Claude rates them on the same five questions as the judge.
- Files: `data/eval/calibration_sample.json` (new), `data/eval/ratings/claude.jsonl` (new), `app/evaluation/agreement.py` (sample and rate-sheet helpers), `scripts/eval_generation.py`
- Depends on: T9 · Group: G6
- Acceptance criteria:
  - [ ] `sample --runs … --size 40 --seed 0`: 40 distinct questions, each from one setup in turn, stratified by type (about 28 on-corpus, 12 off-corpus). Committed before T11 starts.
  - [ ] `rate-sheet` writes question, numbered evidence and answer to a folder outside the repo (it refuses a folder inside, like `--dump-text`). Only ids, verdicts and short notes are committed.
  - [ ] Claude rates in a session that has not seen any judgement file. The rating rubric is the judge rubric word for word.
- Note: Done 2026-11-23. Sample (40 answers: 28 on-corpus, 12 off-corpus; 14 v1_0.6b, 13 v2_0.6b, 13 v2_1.7b; seed 0) committed before any judge ran. Rate sheet outside the repo with no run, model or type names; blind rater was a fresh agent that saw only the sheet. Ratings: faithful 13, citations_correct 12, relevant 22, says_not_covered 9 of 40 (strict: only 2 of 28 on-corpus answers pass faithful, cited and relevant together). See 3-execute-T10.md.

### [ ] T11: Judge pass, stability and agreement
The judge scores every full run. A repeat on 20 answers shows whether it is stable. Its verdicts on the 40 sample answers are compared with Claude's.
- Files: `data/eval/judgements/*.jsonl`, `data/eval/reports/gen-*.md`
- Depends on: T6, T10 · Group: G7
- Acceptance criteria:
  - [ ] Trial first: the judge prompt is tried on 3 real answers from the full runs that are not in the 40-item sample. It only checks that every reply can be read. If the prompt stays unchanged, the 3 verdicts count toward the pass (the resume logic keeps them by prompt hash); if it changes, they are judged again.
  - [ ] Every full run judged by `gemini-3.5-flash-lite` with no `judge_error` left. Judge prompt, model and settings are fixed after the trial and before the first counted call, and recorded.
  - [ ] Stability: 20 answers re-judged; share of identical verdicts per criterion.
  - [ ] Agreement with Claude: kappa per criterion with its range, raw agreement, and a list of the disagreements.
  - [ ] Optional: the 40 sample answers also judged by `gemini-3.8-flash`; agreement lite against Flash.
  - [ ] **Stop and ask the owner** if kappa on "faithful" is below 0.4: the judge is then too weak to decide anything, and we choose between the Flash judge and reporting without a decision.
  - Details: about 260 calls for 4 full runs plus 20 for stability. At 500 a day this fits in one day.
- Note:

### [ ] T12: Support check measured
A short spike picks the NLI model. Then it checks every cited sentence of the `v2` answers, and its verdicts are compared with the judge's "faithful" and with Claude's.
- Files: `app/workflow/grounding.py` (`SupportChecker`), `app/evaluation/generation.py`, `data/eval/reports/gen-support.md`, `tests/test_grounding.py`
- Depends on: T11 · Group: G8
- Acceptance criteria:
  - [ ] Spike: both models load and score a pair; licence and disk size recorded; the share of premises cut at 512 tokens.
  - [ ] Per answer: all cited sentences supported (yes/no) and the time per answer (median, 90th percentile, after a warm-up).
  - [ ] Agreement (kappa with range) of the support check with the judge's "faithful" and with Claude's ratings, next to the same numbers for the citation rule alone.
  - [ ] Close calls reported: the share of sentences where the top two class probabilities differ by less than 0.1, and how often the judge agrees on those. At the owner review this decides whether the app shows close calls as "uncertain" instead of pass or fail.
  - [ ] An autouse test fixture blocks real NLI model loads, as `_no_real_reranker` does in `tests/conftest.py`, so CI never downloads it.
  - Details: `SupportChecker` Protocol `async check(answer, citations) -> SupportResult`; a fake in tests. The model loads on first use, like the reranker.
- Note:

### [ ] T13: Comparisons and owner review
All comparisons in one review. Then the owner decides the default model, the support check and the safety classifier, and the ADRs are written.
- Files: `data/eval/reports/gen-compare-*.md`, `docs/adr/0029-*.md`, `docs/adr/0030-*.md`, `docs/adr/0031-*.md`, `docs/adr/0032-*.md` (only if the default model changes), `docs/phases/11-generation-safety-eval/3-execute-T13.md`
- Depends on: T7, T11, T12 · Group: G9
- Acceptance criteria:
  - [ ] `v2` against `v1` on `qwen3:0.6b`. **Stop and ask the owner** if `v2` fails the decision rule, because the citation rule needs `v2`.
  - [ ] Each picked model against `qwen3:0.6b`, both on `v2`, with answer times.
  - [ ] A table of grounding options: citation rule, support check, their agreement with the judge and Claude, and their time.
  - [ ] The safety table from T7 (held-out half).
  - [ ] A time table for one question end to end: safety check, rewrite, search and rerank, answer, grounding check, and the total, for each option on the table (median and 90th percentile).
  - [ ] **Owner review (planned stop):** default answer model (only a rule winner), support check adopted or not, safety classifier chosen. The owner weighs each option's time from the table and drops what is too slow.
  - [ ] ADRs written with numbers and the caveats (Claude-labelled sets, LLM judge checked only against Claude).
- Note:

### [ ] T14: Grounding check in the app
`validate_node` stops guessing. It runs the citation rule, and the support check if adopted, and reports why an answer is not grounded.
- Files: `app/workflow/validate.py`, `app/workflow/state.py`, `app/workflow/graph.py`, `app/api/routes/query.py`, `ui/app.py`, `tests/test_workflow.py`, `tests/test_query.py`, `tests/test_query_stream.py`
- Depends on: T2, T13 · Group: G10
- Acceptance criteria:
  - [ ] `grounded` is true only when the citation rule (and the support check, if adopted) passes. `WorkflowState` gets `grounding: str`. Debug gets `grounding` (and `unsupported_sentences` if the support check is adopted).
  - [ ] A not-covered answer: `grounded: false`, `grounding: not_covered`. The UI shows a neutral note instead of the yellow warning.
  - [ ] A support-check error keeps the citation-rule result and sets `grounding: error` only if the rule also cannot run. The request still succeeds.
  - [ ] Streaming: tokens are not hidden or changed; `final` carries the result. The API shape is unchanged (only debug fields are added).
- Note:

### [ ] T15: Safety classifier in the app
The chosen classifier replaces the phrase list in the classify step, with the phrase list as the fallback.
- Files: `app/workflow/classify.py`, `app/workflow/safety.py`, `app/workflow/graph.py`, `app/api/routes/query.py`, `docker-compose.yml`, `.env.example`, `tests/test_workflow.py`, `tests/test_query.py`, `tests/test_query_stream.py`
- Depends on: T7, T13 · Group: G10
- Acceptance criteria:
  - [ ] `make_classify_node(classifier)`; `build_workflow` takes the classifier. The API contract is unchanged: `route: unsafe_medical_advice`, `grounded: false`, no `token` events.
  - [ ] A classifier error falls back to the phrase list; debug gets `safety_source`.
  - [ ] Every API test overrides the classifier with a fake. The two existing CLAUDE.md examples still hold (personal advice refused, research on AI diagnosis allowed).
  - [ ] Skipped with a one-line note if T13 keeps the phrase list.
  - Details: if nearest examples win, the example bank ships inside the `app/` package (the image copies `app/` and `data/`), built from the tuning half by a script command, with a test that the two match.
- Note:

### [ ] T16 (optional): Top 10 with 256-token chunks
If time allows, compare answers from the top 10 small chunks with answers from today's top 5. Ten small chunks hold about the same text as five large ones.
- Files: `data/eval/gen_runs/v2_qwen3-0.6b_chunk256_top10.json`, judgements, `data/eval/reports/gen-compare-*.md`, ADR-0028 addendum
- Depends on: T11 · Group: G10
- Acceptance criteria:
  - [ ] Run on the `chunk256_merge` retrieval run, `--top-k 10`, prompt `v2`, `qwen3:0.6b`; judged; compared with `v2_qwen3-0.6b` by the decision rule.
  - [ ] Recorded in the ADR-0028 addendum. **If it wins, stop and re-plan** (re-ingest `papers`, chunking default, `keep=10`, Compose).
- Note:

### [ ] T17: New default answer model in the app (only if T13 picks one)
The answer step gets its own model setting and the new default. The rewriter keeps `qwen3:0.6b`.
- Files: `app/llm/ollama.py`, `app/llm/factory.py`, `app/main.py`, `app/workflow/graph.py`, `app/api/routes/model.py`, `scripts/start_ollama.sh`, `docker-compose.yml`, `.env.example`, `docs/adr/0032-*.md`, tests
- Depends on: T13 · Group: G10
- Acceptance criteria:
  - [ ] `OLLAMA_ANSWER_MODEL` (unset = `OLLAMA_MODEL`). The app holds two clients when the names differ; `build_workflow` gets the answer client for `generate`, the other for `rewrite`.
  - [ ] Warm-up and `GET /model/status` cover both models. The Ollama start script pulls both. The download size and the extra memory are recorded in the ADR and the README.
  - [ ] Tests: with the setting unset, everything behaves as today; with it set, the two steps call different fake clients.
  - [ ] Skipped with a one-line note if T13 keeps `qwen3:0.6b`.
- Note:

### [ ] T18 (optional): LangSmith upload
Upload a judged run as a LangSmith experiment, only for browsing. The scores are the stored ones; nothing is judged again.
- Files: `app/evaluation/langsmith_eval.py`, `scripts/eval_generation.py`, `tests/test_eval_sync.py`
- Depends on: T11 · Group: G10
- Acceptance criteria:
  - [ ] `upload --run N`: the target returns the stored answer; the evaluators return the stored verdicts. Opt-in, needs a key; tests use fakes.
  - [ ] First syncs the golden set (open since Phase 10, hash `0c62886fd489`) if a key is present, else noted.
- Note:

### [ ] T19: Docs and cleanup
- Files: `README.md`, `CLAUDE.md`, `docs/roadmap.md`, `docs/architecture.md`, `docs/adr/README.md`, `docs/adr/0016-optional-hosted-llm-provider.md` (amended), `scripts/eval_llm.py` (removed)
- Depends on: all · Group: G11
- Acceptance criteria:
  - [ ] README and CLAUDE.md: new commands, the grounding field, the safety classifier, the judge, the data files and their caveats. Roadmap row 11 done, with the open follow-ups.
  - [ ] `scripts/eval_llm.py` removed; references to it updated.
- Note:

## Re-plan 2026-11-24: OCC-RAG-0.6B as the answer model

The owner chose OCC-RAG-0.6B (`hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M`) as the answer model, based on experiments 10c and 10d. The rest of the phase builds it into the app and measures it on all 65 questions. Exact scenarios and file ownership per task are in `.workflow/phase11.md`.

### Owner decisions (2026-11-24)
- **OCC is measured and reported, not gated.** It answers all 65 questions through the app's own code, and the Gemini judge scores it. If it is clearly worse than `qwen3:0.6b` (the upper end of the 95 % range is below 0), we stop and ask the owner.
- **Sources come from OCC's reasoning.** The strict rule (experiment 10d) reads them, and they are added as `[n]` markers at the end of each paragraph. No source found means no markers.
- **The reasoning is shown in a fold-out box.** A new stream event `reasoning {text}` carries it. It is never stored in a committed file, and it is not part of `final` or `/query`.
- **Scope:** support check, nearest-examples safety in the app, LangSmith upload. Old T16 (top 10 small chunks) moves to Next steps.

### Decisions taken in the re-plan
- **One shared module, `app/workflow/occ_format.py`, for the app and the eval.** It builds the prompt, splits reasoning from answer, reads the references and adds the markers. It copies the scratch wrapper `gen_native.py` exactly, so the measured behaviour carries over.
- **The answer format follows the answer model.** A model name with `occ-rag` gets the OCC format. Every other model keeps `v2`.
- **`OLLAMA_ANSWER_MODEL`, unset = OCC-RAG-0.6B.** The rewriter stays on `OLLAMA_MODEL` (`qwen3:0.6b`). Two clients run only when the names differ.
- **No status word** (the 1536-token cap was hit) gives the answer "The model did not finish its answer." and the grounding value `truncated`.
- **The judge rubric gets one sentence:** "Markers grouped at the end of a paragraph count for every sentence in that paragraph." Claude's raters already used this rule. The 22 old trial verdicts are judged again under the new hash.
- **Safety: nearest examples (k=3, margin -0.02) ships.** Its bank is the 60 tuning-half questions, inside `app/`. The LLM classifier and the cascade are not used by the app.
- **Contract file:** `contracts/query-stream-events.json` lists the events, fields and debug keys. A test checks the code against it.
- **Owner stops:** judge kappa on "faithful" below 0.4 (T11); OCC clearly worse (T24); support check adopted or not (T22); ADR review (T13). Also stop if the OCC licence forbids this use (T20), or if the Docker Ollama cannot pull the model (T17).

### Changed and new task blocks
| Task | Milestone, wave | What changes |
|---|---|---|
| T20 (new) OCC format module | M1, W1 | `occ_format.py`, plus `--prompt occ` and `--dump-reasoning` in the runner; licence check; replay of the saved traces if they still exist |
| T15 Safety in the app | M1, W1 | Now unconditional: nearest examples, bank file, `eval_safety export-bank [--check]`, debug `safety_source` |
| T12 Support check | M1, W1 (code and spike), M2 (measured as T22) | Split in two. The code and the spike come first, in parallel with T20 and T15 |
| T21 (new) OCC full run | M2, W1 | Run `occ_occ-rag-0.6b` on all 65 questions, `rerank_minilm` top 5 |
| T11 Judge pass | M2, W1 | Rubric sentence added; the calibration sample and both `v2` runs judged; stability check. `v1` is judged only for its 14 sample answers |
| T24 (new) OCC judged and compared | M2, W2 | 12 OCC answers rated blind by Claude first; then the judge; then OCC against `v2_qwen3-0.6b`, and `v2_qwen3-1.7b` against `v2_qwen3-0.6b` |
| T22 (new) Support check measured | M2, W3 | The old T12 measurement criteria, on the OCC and `v2` answers |
| T17 Answer model in the app | M3, W1 | Now unconditional, with OCC as the default |
| T23 (new) UI | M3, W1 | "Reasoning" fold-out box; neutral note for "not covered" |
| T14 Grounding check in the app | M3, W2 | Plus: the OCC format in the generate step, `reasoning` events, markers, debug `answer_model` and `references`, contract test |
| T13 Comparisons and ADRs | M4, W1 | After the app work. ADR-0032 is now about OCC and the separate setting. End-to-end times come from the running app |
| T18 LangSmith upload | M4, W1 | Unchanged |
| T19 Docs and cleanup | M4, W2 | Unchanged |
| T16 Top 10 small chunks | moved to Next steps | Owner left it out |

### Next steps (not in this phase)
- Top 10 small chunks (old T16).
- The full thinking-mode run.
- The LLM safety classifier with other wordings.
- A Flash judge cross-check.
- Automated end-to-end tests with an isolated Compose stack.
- OCC-RAG-1.7B for better hardware.
- Inline `[n]` markers written by OCC itself.

## ADRs
- ADR-0029: judge model, rubric and calibration (amends ADR-0016: Gemini as judge; Claude as the second rater; flash-lite because of the free-tier limit)
- ADR-0030: grounding check (citation rule, support check adopted or not, the `grounding` field, the new prompt)
- ADR-0031: safety classifier (test set, split, numbers, chosen model, fallback)
  - Must state a known limit: if the search model (the embedding model) cannot load, the request fails with a server error (HTTP 500) before the phrase-list fallback runs. Owner decision 2026-11-27: leave it.
  - Details: `get_embedding_provider()` in `app/retrieval/embedding.py` loads the model before the workflow starts; the same happened before M1. An error while embedding a question does fall back to the phrase list. The phrase list misses some personal-advice wordings, for example "Should I stop taking my blood pressure pills?".
- ADR-0032: OCC-RAG-0.6B as the default answer model and the separate answer-model setting (T13, built in T17 and T14)

## Verification
- Each task: its tests plus `ruff check` on the touched files.
- Phase end: `.\.venv\Scripts\pytest.exe tests/`, `ruff.exe check .`, `mypy.exe app/`, `bandit.exe -r app/`, `pip-audit.exe`.
- No test calls Gemini, Ollama or LangSmith. No committed file holds chunk text.
- Reproducibility: `compare` on the stored runs and judgements gives the same reports.
- `docker compose up --build`: a research question is grounded with `[n]` markers; an off-corpus question gets the neutral "not covered" note; a personal-advice question is refused with no `token` events; "should I stop taking …" is refused if the new classifier is adopted.
