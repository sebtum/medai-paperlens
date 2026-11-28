# Phase 11, judging the new model and comparing it (T24): report

## Result

Done on 2026-11-28, and there is no owner stop. The new small model (OCC-RAG) passed more of the 65 test questions than the current small model (29 against 20). The fixed comparison rule still names the current model, because the new one did worse on questions that need two or more sections.

- Details, the rule: the new side replaces the old one only if the whole 95 % range of the difference is above 0 and no question type is clearly worse. The range is +1.5 to +24.6 points, so the first part holds. The second does not: on the multi-section type the new model passed 0 of 9 and the current model 3 of 9.
- Details, owner stop: it applies only if the upper end of the range is below 0. It is +24.6 points. The plan says the new model's result does not block it otherwise.
- Details, trust: the judge is an LLM (Gemini). It was checked only against ratings by Claude, also an LLM. The golden question set is LLM-labelled. Nothing here is human-verified.

## What was built or measured

Claude first rated 12 of the new model's answers without knowing the model, then Gemini judged all 65, then two comparisons were made. No code was changed.

- Details, blind sample: 12 answers drawn with seed 0, 8 on questions the papers can answer and 4 on questions they cannot. The rater got a sheet outside the repo. The key that links sheet items to questions was kept in another folder.
- Details, order: the sample and the ratings were committed (`72d8591`, 19:13:24) before the judge started (19:14:07). No judgement file for this model existed before.
- Details, comparisons: new model against the current small model (`qwen3:0.6b`), and the larger model (`qwen3:1.7b`) against the current small model.

## Numbers

Most of the new model's passes come from saying "not covered" correctly. The question set and all ratings are LLM-made, not human-verified.

A "pass" is one yes or no per answer. If the papers can answer: the answer is backed by the evidence, its source numbers are right, it addresses the question and it does not say "not covered". If they cannot: it says "not covered" and claims nothing unsupported.

| Measure | Current small model | New model |
|---|---|---|
| Passes, all 65 | 20 (31 %) | 29 (45 %) |
| Passes, 45 questions the papers can answer | 7 (16 %) | 11 (24 %) |
| Passes, 20 questions they cannot answer | 13 (65 %) | 18 (90 %) |
| Says "not covered" on the 45 (wrong) | 47 % | 33 % |
| Says "not covered" on the 20 (right) | 75 % | 90 % |
| Backed by evidence, on the 45 | 36 % | 56 % |
| Source numbers right, on the 45 | 33 % | 53 % |
| Addresses the question, on the 45 | 58 % | 56 % |
| Backed by evidence, on the 20 | 65 % | 95 % |
| Automatic citation rule passed, all | 94 % | 89 % |
| Answer time, median / 90th percentile | 12.2 / 17.2 s | 31.6 / 60.6 s |
| Time to first token, median / 90th percentile | 7.6 / 11.2 s | 7.4 / 10.1 s |

Difference in pass rate, new minus current: +13.8 points, 95 % range +1.5 to +24.6. The new model wins 15 questions, loses 6 and ties 44.

| Question type | Questions | Current passes | New passes |
|---|---|---|---|
| factual | 10 | 0 | 6 |
| paraphrased | 10 | 3 | 4 |
| across papers | 8 | 0 | 0 |
| table | 8 | 1 | 1 |
| multi-section | 9 | 3 | 0 |
| not covered by the papers | 20 | 13 | 18 |

- Details, range: the span the true difference likely lies in, found by resampling the questions 1000 times. Its lower end is only just above 0.
- Details, where passes come from: 18 of the 29 passes are "not covered" on questions the papers cannot answer. The other 11 are real answers, out of 26 real answers on answerable questions.
- Details, multi-section losses: three questions with three different causes. One was a wrong "not covered" (question q037), one a real answer that failed (q041), one an answer cut off before its end (q042).
- Details, real answers only (answerable questions, no "not covered", no cut-off): backed by evidence 14 of 26 new against 8 of 24 current; source numbers right 13 of 26 against 7 of 24; addresses the question 25 of 26 against 22 of 24. The two models answered different sets of questions, so this is not a like-for-like comparison.
- Details, speed: the new model's full answer takes about 2.6 times as long (medians). The times come from different days (2026-11-23 and 2026-11-28), and the model server's prompt cache was off for the new run. "First token" is the first word piece of the raw output; for the new model that is hidden reasoning, not the first word a user would read.
- Details, two slow-case values: the run report gives 63.1 s for the new model's 90th percentile, this comparison 60.6 s. Both come from the same 65 times and differ only in how the percentile is calculated.

Larger model against the current small model: 24 against 20 passes (37 % against 31 %), difference +6.2 points, range -4.6 to +18.5. The current small model stays: the range reaches below 0, and the larger model is clearly worse on questions the papers cannot answer (5 against 13 of 20). Its median answer time is 23.2 s.

### Does the judge agree with Claude on the new model's answers?

On the 12 rated answers they mostly agree, but this says little: 8 of the 12 sampled answers are the identical "not covered" text. Only 4 are real answers, so this is a weak check of the judge on this model and not a calibration.

| Question to the rater | Agreement score (kappa) | 95 % range | Same answer |
|---|---|---|---|
| backed by evidence | +0.56 | -0.13 to +1.00 | 83 % |
| source numbers right | +0.40 | -0.20 to +1.00 | 75 % |
| addresses the question | +1.00 | +1.00 to +1.00 | 100 % |
| says "not covered" | +1.00 | +1.00 to +1.00 | 100 % |
| pass | +0.80 | +0.43 to +1.00 | 92 % |

- Details, kappa: agreement with the luck part removed; 1 is full agreement, 0 is what luck would give.
- Details, the 4 real answers: both agree on "backed by evidence" for 3, on source numbers for 2, and on the other two questions for all 4. The judge passed 1 of them, Claude none. Where they differed on these 4 (questions q015 and q064), the judge was the more lenient one.
- Details, judge inconsistency: the full run holds 33 identical "not covered" answers. The judge's own instructions say such an answer counts as backed by evidence with right source numbers. For 4 of them (q031, q035, q037, q040, all answerable) it said no to both. No pass changes, because these fail anyway. Following the instructions, the two rates on the 45 answerable questions would be 64 % and 62 %, not 56 % and 53 %. No verdict was edited.

## Checks run

All planned checks passed. The judge stopped once on the free per-minute limit and finished on the second run.

| Check | Result |
|---|---|
| `eval_generation sample --runs occ_occ-rag-0.6b --size 12 --seed 0` | exit 0; 12 entries, 8 answerable and 4 not |
| `eval_generation rate-sheet` | exit 0 (search index on `localhost:6333`) |
| Search of the rating sheet for giveaways | no model name, run name, question id or type key; ordinary type words such as "factual" appear only in the rating instructions (2) and in paper evidence (11) |
| `eval_generation rate-import` | exit 0; 1 header line and 12 ratings; 0 values differ from the rater's file |
| Rater notes against paper evidence | longest shared piece 21 characters |
| `eval_generation judge --run occ_occ-rag-0.6b` | first run exit 1 (per-minute limit, 29 saved); second run exit 0, 36 judged, 29 skipped |
| Verdict file | 65 verdicts, 0 judge errors, no "server busy" (503) errors, 66 Gemini calls in total |
| Judge settings | settings hash `63c235df2eb7` and prompt hash `33d1e9869f5e` equal in this file and both earlier full-run files |
| Both comparisons run again to a scratch file | identical to the saved reports |
| `eval_generation agreement` (screen only) | exit 0; no owner stop line |
| Copied text, comparison reports | at most 19 characters shared with paper text, 23 with answers |
| Copied text, verdict file against paper text | one judge reason (q041) shared 75 characters; blanked, see below |
| Copied text, verdict file against model answers | longest 90 characters (judge reason for q059); 2 cases above 60 |

- Details, tests: none added, because only data and report files changed.
- Details, copied text method: lower case, repeated spaces joined, compared with all 595 stored paper chunks.

## Differences from the plan

Small process differences, and one judge reason removed. None changes a verdict or a number.

- Details, removed reason: the judge's reason text for question q041 repeated 10 words of a paper that the model's answer did not contain. It was replaced by "(removed: the judge reason quoted paper text)", as was done earlier for one other verdict. The comparison report is identical after the change.
- Details, judge pace: the judge was resumed with 4.5 seconds between calls instead of 4.0. The free limit is 15 calls a minute, and 4.0 seconds sits exactly on it (a guess why it was hit). The waiting time is not part of the judge settings hash.
- Details, order: the comparison of the larger model was made first, while waiting for the limit to reset.
- Details, process record: the task could start only after two check helpers marked the two earlier tasks as finished (owner-approved). The task helper was not allowed to write this report file, so the main session saved it.

## Needs the owner

Nothing is blocked. Two facts are worth knowing.

- Older files: with the same method, the already committed verdict files share pieces with paper text of up to 97 characters (first-prompt run of the current model), 86 (larger model) and 69 (current model). The two longest cases known from the judge task also appear in committed answers. These files were not touched.
- Comparison rule: the plan keeps the new model as the app's answer model. The rule's "current model stays" line and the longer answer time are the points to weigh if that is ever reopened.

## Files changed

Data and report files only.

- Committed in `72d8591`: `data/eval/occ_rating_sample.json`, `data/eval/ratings/claude_occ.jsonl`
- New: `data/eval/judgements/occ_occ-rag-0.6b__gemini-3.5-flash-lite.jsonl`, `data/eval/reports/gen-compare-occ-vs-v2_qwen3-0.6b.md`, `data/eval/reports/gen-compare-v2_qwen3-1.7b-vs-v2_qwen3-0.6b.md`, this report
