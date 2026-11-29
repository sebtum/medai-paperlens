# Phase 11, measuring the support check (T22): report

## Result

Done on 2026-11-28. The support check, as built, says "not supported" to almost every answer it reads, including most answers the judge calls backed by the evidence. The recommendation is not to adopt it.

- Details, the main numbers: it accepted 2 of 25 checked answers of the new small model (OCC-RAG) and 1 of 35 of the current small model (`qwen3:0.6b`). It rejected 13 of 15 and 9 of 9 answers that the judge calls faithful.
- Details, why: sentences copied word for word out of a paper piece were accepted only 13 of 99 times when the check read the whole piece. They were accepted 99 of 99 times when it read only that sentence.
- Details, trust: the golden question set is LLM-labelled (Claude). The judge is an LLM (Gemini), and the second rater is Claude, also an LLM. Nothing here is human-verified.

## What was built or measured

A new `support` command runs the check and the older citation rule over stored answers and compares both with the stored ratings. It calls no language model and changes nothing in the app.

| Term | Meaning |
|---|---|
| Support check | A small local model reads the cited paper piece and one answer sentence, and says whether the piece implies the sentence |
| Citation rule | Looks only at the source numbers such as [1]; reads no paper text |
| Faithful | The rater says every claim in the answer is backed by the evidence |
| Checked answer | An answer with at least one sentence that carries a source number, so the check has something to read |
| Kappa | Agreement with the luck part removed; 1 is full agreement, 0 is what luck would give |

- Details, command: `eval_generation support --run occ_occ-rag-0.6b --run v2_qwen3-0.6b --note <conditions> --out data/eval/reports/gen-support.md`.
- Details, model: `cross-encoder/nli-deberta-v3-xsmall`, the checker's default. The second candidate from the earlier trial was not measured.
- Details, full report: `data/eval/reports/gen-support.md` (ids and numbers only).

## Numbers

All numbers rest on LLM-made questions and ratings, not human-verified ones. The check agrees with the judge about as well as a rule that reads nothing and rejects every answer with a source number.

| Measure | New model | Current small model |
|---|---|---|
| Checked answers, of 65 | 25 | 35 |
| All cited sentences supported | 2 of 25 | 1 of 35 |
| Single sentences supported | 2 of 25 | 6 of 77 |
| Unfaithful answers it rejected (judge) | 10 of 10 | 25 of 26 |
| Faithful answers it rejected (false alarms) | 13 of 15 | 9 of 9 |
| Time per checked answer, median / 90th percentile | 271 / 771 ms | 680 / 1259 ms |

Median is the middle answer. Nine in ten answers were faster than the 90th percentile.

### Agreement with the judge

| Method | New, all 65 | New, 25 checked | Small, all 65 | Small, 35 checked |
|---|---|---|---|---|
| Support check | +0.18 (-0.06 to +0.41) | +0.11 (+0.03 to +0.33) | +0.38 (+0.16 to +0.60) | -0.05 (-0.16 to -0.05) |
| Citation rule alone | +0.40 (+0.21 to +0.63) | undefined | +0.04 (-0.06 to +0.16) | +0.04 (+0.01 to +0.13) |
| Rule and support check together | +0.46 (+0.24 to +0.66) | +0.11 | +0.38 (+0.15 to +0.60) | -0.05 |
| Reads nothing, rejects every checked answer | +0.13 (-0.10 to +0.36) | undefined | +0.41 (+0.20 to +0.63) | undefined |

- Details, brackets: the span the true value likely lies in (95 % range, 1000 resamples). On checked answers the ranges are not reliable, because the check says yes only once or twice.
- Details, undefined: one side gives the same verdict for every answer, for example the citation rule passes all 25.
- Details, "all 65": answers with nothing to check count as passed by the support check. Most of the agreement in these columns comes from those answers.
- Details, together: for the new model, adding the check to the rule raises kappa from +0.40 to +0.46. It also raises the unfaithful answers rejected from 7 to 17 of 21, and the false alarms from 0 to 13 of 44.

### Agreement with Claude

Claude rated only 12 and 13 of these answers, and only 3 and 6 of them were checked. These numbers say very little.

| Method | New, 12 rated | New, 3 checked | Small, 13 rated | Small, 6 checked |
|---|---|---|---|---|
| Support check | +0.56 (-0.13 to +1.00) | undefined | +0.84 (+0.52 to +1.00) | undefined |
| Citation rule alone | +0.43 (+0.23 to +1.00) | undefined | -0.15 (-0.44 to -0.11) | undefined |
| Rule and support check together | +0.80 (+0.43 to +1.00) | undefined | +0.70 (+0.32 to +1.00) | undefined |
| Reads nothing, rejects every checked answer | +0.56 | undefined | +0.84 | undefined |

- Details, the high values: the support check scores exactly the same as the rule that reads nothing, in both runs. So they do not show that it reads well.

### Which sentences the check reads, and against what

The check reads only sentences that carry a source number, and only the text of the cited paper pieces. The judge counts numbers at the end of a paragraph for every sentence in it; the check does not.

| Sentences | New model | Current small model |
|---|---|---|
| All, without the fixed "not covered" sentence | 40 | 169 |
| Checked (carry a number) | 25 | 77 |
| Skipped, numbers only at the paragraph end (judge counts them) | 5, in 2 answers | 58, in 18 answers |
| Skipped, an earlier sentence has a number | 0 | 13, in 7 answers |
| Skipped, no number in the paragraph | 10, in 7 answers | 21, in 9 answers |
| Fixed "not covered" sentence, skipped on purpose | 33 | 35 |
| Checked, but the number points at no evidence | 0 | 4 |

- Details, effect of the end-of-paragraph difference: a variant that copies the end numbers onto the skipped sentences changed pass or fail on 0 of 2 and 0 of 18 affected answers. It would matter if the check accepted more.
- Details, evidence: the check reads the piece's text without the title, section and page line that the answer model and the judge also saw. With several numbers, the best-scoring cited piece decides.
- Details, length: the model reads at most 512 word pieces. This cut a paper piece in 0 of 47 pairs for the new model and 2 of 102 for the current one (one sentence, question q021). So cutting does not explain the result.
- Details, why sentences fail: of the failed sentences, the new model's run has 18 "neutral" (neither implied nor denied) and 5 "contradiction". The current model's run has 64, 3, and 4 with nothing to read.
- Details, very short answers: 7 of the new model's 25 checked sentences have fewer than 4 words, such as a bare number. The check accepted none, although the judge calls 6 of those 7 answers faithful. It never sees the question.

### Answers with nothing to check

The check lets all of them pass, so the app would have to treat them through the citation rule.

| Kind | New model: judge yes / no | Current small model: judge yes / no |
|---|---|---|
| "Not covered" (33 and 28 answers) | 29 / 4 | 19 / 9 |
| No source numbers (7 and 2 answers) | 0 / 7 | 1 / 1 |

- Details, how each number treats them: the support check passes both kinds. The citation rule passes "not covered" and fails "no source numbers". "Together" follows the rule. The "checked" columns leave them out.
- Details, judge errors: the judge called some answers unfaithful that hold only the fixed sentence, against its own instructions: questions q031, q035, q037, q040 (new model) and q004, q008, q009, q031, q036 (current model). No verdict was edited.

### Close calls

Close calls are almost absent, so showing them as "uncertain" would change next to nothing. A close call is a sentence where the model's two highest scores are less than 0.1 apart.

- Details, new model: 0 of 25 checked sentences.
- Details, current small model: 1 of 73 (question q056). It was labelled supported. The answer still failed on other sentences, and the judge also calls it unfaithful, so they agree on 1 of 1.
- Details, limit: the judge rates whole answers, so agreement on close calls can only be measured per answer.

## Checks run

All code checks pass, including the full test suite and the dependency audit.

| Check | Result |
|---|---|
| `pytest tests/test_eval_support.py` | 37 passed |
| `pytest tests/` (main session, afterwards) | 1155 passed |
| `ruff check .` | passed |
| `ruff format --check app scripts tests` (main session) | clean |
| `mypy app/` | no issues in 53 files |
| `bandit -r app/ -c pyproject.toml` | exit 0 |
| `pip-audit` (main session) | no known vulnerabilities |
| Trial, 5 answers per run | first try failed (see below), then exit 0 in 20 s |
| Full measurement, four times | exit 0; 120, 168, 193 and 203 s |
| Report against all 595 paper pieces | longest shared text 33 characters, a general technical phrase |
| Report against both runs' answers | longest shared text 18 characters |

- Details, bug found by the trial: the connection to the search index was closed after the first run and reused for the second. It is fixed and has a test.
- Details, repeat runs: the headline pass and fail counts were the same in all four full runs. With times removed, the first two reports are identical. The last two differ only in the added "reads nothing" rows and one reworded line.
- Details, time spread over four runs (median, then 90th percentile): new model 270 to 280 ms and 760 to 820 ms; current small model 674 to 997 ms and 1190 to 2567 ms. The report holds the last run. Other light work ran during the second and third runs, and only waiting commands during the last.
- Details, conditions: processor only (no graphics card). The main session's short test command may have run during a measurement. Loading the model took about 1 s in these runs; the earlier trial measured about 9 s.
- Details, free memory: not recorded during the runs. The permission system refused both read-only queries the task helper tried, and it did not try another way. Just before the helper started, the main session had measured 3.89 GB free.
- Details, outside services: no Gemini, Ollama or LangSmith calls. The model was loaded from the local copy with downloads switched off.

## Differences from the plan

The planned numbers are all there. A few comparisons that help read them were added, all inside this task's own files.

- Details, one command for both runs: `--run` is given twice, so one report holds both. A call with one run writes a report with that run only.
- Details, no save-and-resume: not needed, since a full run takes under 4 minutes (the limit for needing it was about 10).
- Details, added: the "together" method, the "reads nothing" row, the end-of-paragraph variant, the comparison with "source numbers right", the copied-sentence control, the short-sentence count and the failure kinds.
- Details, length count: the 512 limit was counted once by a one-off script and passed into the report as a note.
- Details, timing lock file: not created, because task helpers are not allowed to create it.
- Details, other ratings: further study files hold more Claude ratings of the current small model's answers. They were not used, since the task names two files.

## Needs the owner

One decision: should the app adopt the support check? The recommendation is option A.

| Option | What it means in practice |
|---|---|
| A. Do not adopt (recommended) | "Grounded" rests on the citation rule alone. No extra model and no extra time. Of the new model's 25 answers with source numbers, the 10 the judge calls unfaithful would still show as grounded |
| B. Adopt as built | 23 of those 25 answers would show as not grounded, 13 of them wrongly by the judge. Adds about 0.3 s per such answer (slow case 0.8 s) and a model of about 300 MB |
| C. Do not adopt now, build and measure a changed check later | The check would read single sentences or short passages of a paper piece, and short answers together with the question. New code, a new measurement and likely more time per answer. Untested |

- Details, why A: with B the warning would appear on nearly every cited answer, so a user could learn little from it. The check scores about the same as rejecting every cited answer unread.
- Details, option C: the copied-sentence control points to reading a whole piece at once as the main problem. It does not show that a changed check would agree with the judge. It fits the list of next steps.
- Details, "uncertain" display: not worth building, with 0 and 1 close calls.
- Details, if A: the app work for the grounding step leaves the support check out.

## Files changed

Three code files and one report; the app's behaviour is unchanged.

- New: `app/evaluation/support_eval.py`, `tests/test_eval_support.py`, `data/eval/reports/gen-support.md`, this report
- Changed: `scripts/eval_generation.py` (the `support` subcommand)
