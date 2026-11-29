# Decision records and end-to-end times (T13)

## Result

Done. The four new decision records are written and the app's answer time is measured. All four records wait for the owner's review.

- Details: status in each record is `Proposed`. Written by a task agent; the times were measured by the lead.

## What was built or measured

Four records say what was decided and which numbers support it. The older record on the hosted provider got a short amendment, and the experiments report got the results of the full runs.

| Record | Subject |
|---|---|
| `docs/adr/0029-answer-judge.md` | The language model that scores answers |
| `docs/adr/0030-grounding-check.md` | When an answer counts as backed by sources |
| `docs/adr/0031-safety-classifier.md` | How personal medical questions are refused |
| `docs/adr/0032-occ-answer-model.md` | The new answer model and its setting |

- Details: also `docs/adr/0016-optional-hosted-llm-provider.md`, `docs/adr/README.md`, `experiments-report.md`.

## Numbers

Writing the answer takes almost all of the time. The middle question took about 30 s; the slowest took about 100 s and gave no answer.

| Step | Median ms | Slowest of 5, ms |
|---|---|---|
| safety check | 22 | 24 |
| rewrite | 662 | 698 |
| search | 45 | 57 |
| rerank | 1646 | 1825 |
| answer | 28093 | 97949 |
| grounding check | 1 | 1 |
| total | 30070 | 100542 |

- Details: 2026-11-29, five questions (q001, q011, q021, q029, q037), one run each, after one uncounted warm-up. The "90th percentile" (the value 90 % of runs stay under) by nearest rank is the slowest of five. App started from the working tree at `97ecad9`, not Docker Compose; Windows Ollama 0.40.19 with its prompt cache off; search database in Docker. Free memory 4.0 GB before the app started and 0.86 GB with the models loaded, Chrome open. Per-question values are in the answer model record.

## Checks run

The record numbers were recomputed from the committed files where such a file exists.

- Details: judge agreement on the 12 new-model answers rerun with `eval_generation agreement` (no model call) and equal; status counts, rating sample and safety split recounted; time table recomputed from the raw timing lines. Link, table and path check over the changed documents: no findings.
- Details, not confirmable from a committed file: the raw timing lines (temporary folder only), the memory figures during the timing, the split of 1.3 to 1.5 GB between the two models, the prompt-cache size seen in the local Ollama log, the judge call counts (task reports only).

## Differences from the plan

Two things in the older task description were not done.

- Details: the old and new prompt were never compared by the decision rule, because the old prompt was judged only on its 14 sample answers. End-to-end times were measured for the shipped setup only, not for each option.
- Details: the lead removed two citations of an uncommitted working file from the judge record and the answer model record.

## Needs the owner

Review the four records and decide two open points.

- Details: whether committed answers and judge texts may copy stretches of paper text; whether LangSmith tracing may keep the new model's reasoning, which quotes paper text.

## Files changed

- `docs/adr/0029-answer-judge.md`, `0030-grounding-check.md`, `0031-safety-classifier.md`, `0032-occ-answer-model.md` (new)
- `docs/adr/0016-optional-hosted-llm-provider.md`, `docs/adr/README.md`
- `docs/phases/11-generation-safety-eval/experiments-report.md`
