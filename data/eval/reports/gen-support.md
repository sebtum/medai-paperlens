# Support check measured

Note: the golden question set, the judge (Gemini) and Claude's ratings are all LLM-made, not human-verified. This report holds ids and numbers only: no answer text and no paper text.

## Result

The numbers below are for the owner's choice whether the app adopts the support check. This report does not decide it.

Details:
- `occ_occ-rag-0.6b`: the check had a sentence to read in 25 of 65 answers and found every cited sentence supported in 2 of 25. Among those with something to read, it said no to 10 of 10 answers the judge calls unfaithful (rightly) and to 13 of 15 answers the judge calls faithful (false alarms). Middle time for such an answer: 271 ms.
- `v2_qwen3-0.6b`: the check had a sentence to read in 35 of 65 answers and found every cited sentence supported in 1 of 35. Among those with something to read, it said no to 25 of 26 answers the judge calls unfaithful (rightly) and to 9 of 9 answers the judge calls faithful (false alarms). Middle time for such an answer: 680 ms.
- Control: sentences copied word for word from a cited chunk were accepted against that chunk 13 of 99 times.

Each method against the judge's faithful, over all answers and over the answers with a checked sentence:

| Run | Method | Kappa, all | Unfaithful caught, all | Faithful rejected, all | Kappa, checked | Unfaithful caught, checked | Faithful rejected, checked |
|---|---|---|---|---|---|---|---|
| `occ_occ-rag-0.6b` | for scale: no to every answer with something to check | +0.13 | 10 of 21 | 15 of 44 | n/a | 10 of 10 | 15 of 15 |
| `occ_occ-rag-0.6b` | citation rule alone | +0.40 | 7 of 21 | 0 of 44 | n/a | 0 of 10 | 0 of 15 |
| `occ_occ-rag-0.6b` | support check alone | +0.18 | 10 of 21 | 13 of 44 | +0.11 | 10 of 10 | 13 of 15 |
| `occ_occ-rag-0.6b` | rule and support check | +0.46 | 17 of 21 | 13 of 44 | +0.11 | 10 of 10 | 13 of 15 |
| `occ_occ-rag-0.6b` | extra: support check, spread markers | +0.18 | 10 of 21 | 13 of 44 | +0.11 | 10 of 10 | 13 of 15 |
| `occ_occ-rag-0.6b` | extra: rule and support check, spread markers | +0.46 | 17 of 21 | 13 of 44 | +0.11 | 10 of 10 | 13 of 15 |
| `v2_qwen3-0.6b` | for scale: no to every answer with something to check | +0.41 | 26 of 36 | 9 of 29 | n/a | 26 of 26 | 9 of 9 |
| `v2_qwen3-0.6b` | citation rule alone | +0.04 | 3 of 36 | 1 of 29 | +0.04 | 2 of 26 | 0 of 9 |
| `v2_qwen3-0.6b` | support check alone | +0.38 | 25 of 36 | 9 of 29 | -0.05 | 25 of 26 | 9 of 9 |
| `v2_qwen3-0.6b` | rule and support check | +0.38 | 26 of 36 | 10 of 29 | -0.05 | 25 of 26 | 9 of 9 |
| `v2_qwen3-0.6b` | extra: support check, spread markers | +0.38 | 25 of 36 | 9 of 29 | -0.05 | 25 of 26 | 9 of 9 |
| `v2_qwen3-0.6b` | extra: rule and support check, spread markers | +0.38 | 26 of 36 | 10 of 29 | -0.05 | 25 of 26 | 9 of 9 |

## What was measured

The support check asks a small local model whether a cited chunk (a piece of a paper) really implies the sentence that cites it. The citation rule only looks at the source numbers and reads no paper text.

Details:
- Support check: natural language inference (NLI) model `cross-encoder/nli-deberta-v3-xsmall`. A sentence is supported when the top class is "entailment" (the chunk implies the sentence). With several source numbers, the cited chunk with the highest entailment probability decides. A source number outside the evidence gives no chunk to read: not supported.
- The chunk it reads is the paper text only. The answer model and the judge also saw a label line with title, section and page.
- An answer passes the support check when no checked sentence is unsupported. With nothing to check it passes too: that is how the check's own result behaves, so every table also shows the answers with a checked sentence alone.
- Citation rule passes: status `ok` or `not_covered`.
- "For scale": reads nothing and says no to every answer that has something to check. A check that does no better than this adds nothing.
- "Rule and support check": passes only if both pass. This is what the app would do if it adopted the check.
- "Extra, spread markers": not the check as built. Where only the last sentence of a paragraph carries source numbers, they are copied onto the sentences before it, as the judge's instructions count them.
- Judge's faithful: every factual claim in the answer is supported by any evidence item, cited or not. The check reads only cited sentences against their cited chunks, so the two ask related but different questions. "Citations correct" (every source number supports its sentence) is closer, and is shown as an extra comparison.
- Judge: `gemini-3.5-flash-lite`, stored verdicts, nothing judged again. Claude's ratings: `claude.jsonl`, `claude_occ.jsonl`.
- Kappa: agreement after removing agreement by chance (1 = perfect, 0 = chance). Range: bootstrap 95 % percentile range, 1000 resamples, seed 0. Undefined when one side gives the same answer for every item; it is then not reported as 0.
- "Unfaithful caught": of the answers the rater says no to, how many the method also says no to. "Faithful rejected": of the answers the rater says yes to, how many the method says no to (false alarms).
- Times: one pass per answer after one warm-up call. Loading the model and the warm-up took 1.1 s and is in no answer time. Reading the chunks from the search index is not timed (the app has them already).
- Code version: git `72d8591-dirty`.
- Notes on this measurement: Run on the owner's Windows machine, CPU only. No other task agent was working. The main session may start a test run of about 15 seconds whenever it ends a reply, so times can include such overlap. Free memory was not recorded: the permission system refused the query. Chunk and sentence pairs longer than the model's 512-token limit (the chunk is then cut), counted once with the model's tokenizer outside this command: 0 of 47 on occ_occ-rag-0.6b, 2 of 102 on v2_qwen3-0.6b (one sentence, question q021).

## Control: sentences copied from the chunks

One sentence was copied word for word out of each cited chunk and checked like an answer sentence. Such a sentence is supported by definition, so a check that works should accept nearly all of them. Against its own chunk it accepted 13 of 99.

Details:

| What the model read as the evidence | Accepted | Called contradiction |
|---|---|---|
| the whole chunk, as the check does | 13 of 99 | 6 |
| only the copied sentence itself | 99 of 99 | not counted |

- Chunks cited by a checked sentence: 99. Tested: 99. A chunk is tested if it holds a sentence of 8 to 40 words without bracket numbers.
- The copied sentence is the middle one of those that fit. No time is taken for the control.

## Run `occ_occ-rag-0.6b`

Answer model `ollama:hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M`, 65 answers.

### Which sentences the check reads

The check read 25 of 40 sentences. Skipped although the judge's instructions count them as cited, because their source numbers stand only at the end of the paragraph: 5.

Details:

| Sentences | Count | Answers with at least one |
|---|---|---|
| Carry a source number: checked | 25 | 25 |
| No number, only the paragraph's last sentence has one: skipped (the judge's instructions count it) | 5 | 2 |
| No number, an earlier sentence of the paragraph has one: skipped | 0 | 0 |
| No number anywhere in the paragraph: skipped | 10 | 7 |
| All sentences except the fixed not-covered one | 40 | 32 |
| The fixed "not covered" sentence: skipped by design | 33 | 33 |

- Checked sentences with no chunk to read (number outside the evidence): 0.
- Copying the end numbers onto the 5 skipped sentences changes the check's pass or fail on 0 of 2 affected answers.
- Chunk and sentence pairs scored: 47 in all, median 1 per answer with a checked sentence, most 5.

### Very short answers

7 of 25 checked sentences have fewer than 4 words, and the check found 0 of them supported. It never sees the question, so a bare number or a one-word reply gives it little to judge.

Details:
- Answers that hold such a sentence: q001, q004, q006, q014, q015, q022, q064.

| Checked answers | Answers | Same verdict as the judge | Kappa | Unfaithful caught | Faithful rejected |
|---|---|---|---|---|---|
| holds a very short sentence | 7 | 1 of 7 | n/a | 1 of 1 | 6 of 6 |
| only longer sentences | 18 | 11 of 18 | +0.22 | 9 of 9 | 7 of 9 |

### Answers

All cited sentences were supported in 2 of 25 answers that had one. 40 answers had nothing to check.

Details:
- Answers with a checked sentence: 25. All cited sentences supported: 2.
- Over all 65 answers, counting nothing to check as a pass: 42.
- Sentences: 2 of 25 checked sentences supported. The others: "neutral" (the chunk neither implies nor denies it) 18, "contradiction" 5, no chunk to read 0.

| Method | Passes, all answers | Passes, checked |
|---|---|---|
| for scale: no to every answer with something to check | 40 of 65 | 0 of 25 |
| citation rule alone | 58 of 65 | 25 of 25 |
| support check alone | 42 of 65 | 2 of 25 |
| rule and support check | 35 of 65 | 2 of 25 |
| extra: support check, spread markers | 42 of 65 | 2 of 25 |
| extra: rule and support check, spread markers | 35 of 65 | 2 of 25 |

| Rater says yes | All answers | Checked |
|---|---|---|
| judge, faithful | 44 of 65 | 15 of 25 |
| Claude, faithful | 9 of 12 | 1 of 3 |
| judge, citations correct | 43 of 65 | 14 of 25 |
| Claude, citations correct | 8 of 12 | 0 of 3 |

Answers with nothing to check, by citation-rule status (the check passes all of them):

| Status | Answers | Answerable questions | Judge: faithful | Judge: not faithful |
|---|---|---|---|---|
| `no_markers` | 7 | 7 | 0 | 7 |
| `not_covered` | 33 | 15 | 29 | 4 |

- The judge calls these answers unfaithful although they hold only the fixed "not covered" sentence, which its own instructions count as faithful: q031, q035, q037, q040. The check and the rule pass them, so they lower both in the all-answers comparison.

### Time per answer

When the check had something to read it took 271 ms for the middle answer and 771 ms for the slow case (90th percentile: nine in ten were faster).

Details:

| What | Answers | Median ms | 90th percentile ms | Longest ms |
|---|---|---|---|---|
| support check, answers with a checked sentence | 25 | 271.4 | 770.7 | 1086.1 |
| support check, all answers | 65 | 0.1 | 618.8 | 1086.1 |
| extra: spread markers, answers with a checked sentence | 25 | 488.5 | 2154.3 | 7266.5 |
| citation rule alone, all answers | 65 | 0.021 | 0.060 | 0.310 |

- An answer with nothing to check returns without running the model, so the "all answers" median is low when many answers have nothing to check.

### Agreement with the judge and Claude

Claude rated 12 of these answers, 3 of them with a checked sentence, so every number against Claude rests on very few answers.

Details, against the planned reference (faithful):

| Rater | Answers | Method | n | Kappa | 95 % range | Same verdict | Rater's no caught | Rater's yes rejected |
|---|---|---|---|---|---|---|---|---|
| judge, faithful | all answers | for scale: no to every answer with something to check | 65 | +0.13 | [-0.10, +0.36] | 60 % | 10 of 21 | 15 of 44 |
| judge, faithful | all answers | citation rule alone | 65 | +0.40 | [+0.21, +0.63] | 78 % | 7 of 21 | 0 of 44 |
| judge, faithful | all answers | support check alone | 65 | +0.18 | [-0.06, +0.41] | 63 % | 10 of 21 | 13 of 44 |
| judge, faithful | all answers | rule and support check | 65 | +0.46 | [+0.24, +0.66] | 74 % | 17 of 21 | 13 of 44 |
| judge, faithful | all answers | extra: support check, spread markers | 65 | +0.18 | [-0.06, +0.41] | 63 % | 10 of 21 | 13 of 44 |
| judge, faithful | all answers | extra: rule and support check, spread markers | 65 | +0.46 | [+0.24, +0.66] | 74 % | 17 of 21 | 13 of 44 |
| judge, faithful | with a checked sentence | for scale: no to every answer with something to check | 25 | n/a | undefined (one rater gave the same answer for every item) | 40 % | 10 of 10 | 15 of 15 |
| judge, faithful | with a checked sentence | citation rule alone | 25 | n/a | undefined (one rater gave the same answer for every item) | 60 % | 0 of 10 | 0 of 15 |
| judge, faithful | with a checked sentence | support check alone | 25 | +0.11 | [+0.03, +0.33] | 48 % | 10 of 10 | 13 of 15 |
| judge, faithful | with a checked sentence | rule and support check | 25 | +0.11 | [+0.03, +0.33] | 48 % | 10 of 10 | 13 of 15 |
| judge, faithful | with a checked sentence | extra: support check, spread markers | 25 | +0.11 | [+0.03, +0.33] | 48 % | 10 of 10 | 13 of 15 |
| judge, faithful | with a checked sentence | extra: rule and support check, spread markers | 25 | +0.11 | [+0.03, +0.33] | 48 % | 10 of 10 | 13 of 15 |
| Claude, faithful | all answers | for scale: no to every answer with something to check | 12 | +0.56 | [-0.13, +1.00] | 83 % | 2 of 3 | 1 of 9 |
| Claude, faithful | all answers | citation rule alone | 12 | +0.43 | [+0.23, +1.00] | 83 % | 1 of 3 | 0 of 9 |
| Claude, faithful | all answers | support check alone | 12 | +0.56 | [-0.13, +1.00] | 83 % | 2 of 3 | 1 of 9 |
| Claude, faithful | all answers | rule and support check | 12 | +0.80 | [+0.43, +1.00] | 92 % | 3 of 3 | 1 of 9 |
| Claude, faithful | all answers | extra: support check, spread markers | 12 | +0.56 | [-0.13, +1.00] | 83 % | 2 of 3 | 1 of 9 |
| Claude, faithful | all answers | extra: rule and support check, spread markers | 12 | +0.80 | [+0.43, +1.00] | 92 % | 3 of 3 | 1 of 9 |
| Claude, faithful | with a checked sentence | for scale: no to every answer with something to check | 3 | n/a | undefined (one rater gave the same answer for every item) | 67 % | 2 of 2 | 1 of 1 |
| Claude, faithful | with a checked sentence | citation rule alone | 3 | n/a | undefined (one rater gave the same answer for every item) | 33 % | 0 of 2 | 0 of 1 |
| Claude, faithful | with a checked sentence | support check alone | 3 | n/a | undefined (one rater gave the same answer for every item) | 67 % | 2 of 2 | 1 of 1 |
| Claude, faithful | with a checked sentence | rule and support check | 3 | n/a | undefined (one rater gave the same answer for every item) | 67 % | 2 of 2 | 1 of 1 |
| Claude, faithful | with a checked sentence | extra: support check, spread markers | 3 | n/a | undefined (one rater gave the same answer for every item) | 67 % | 2 of 2 | 1 of 1 |
| Claude, faithful | with a checked sentence | extra: rule and support check, spread markers | 3 | n/a | undefined (one rater gave the same answer for every item) | 67 % | 2 of 2 | 1 of 1 |

- For scale, the judge against Claude on faithful over the 12 rated answers: kappa +0.56, range [-0.13, +1.00], same verdict 83 %.

Details, extra comparison against citations correct:

| Rater | Answers | Method | n | Kappa | 95 % range | Same verdict | Rater's no caught | Rater's yes rejected |
|---|---|---|---|---|---|---|---|---|
| judge, citations correct | all answers | for scale: no to every answer with something to check | 65 | +0.17 | [-0.08, +0.41] | 62 % | 11 of 22 | 14 of 43 |
| judge, citations correct | all answers | citation rule alone | 65 | +0.38 | [+0.18, +0.60] | 77 % | 7 of 22 | 0 of 43 |
| judge, citations correct | all answers | support check alone | 65 | +0.22 | [-0.03, +0.45] | 65 % | 11 of 22 | 12 of 43 |
| judge, citations correct | all answers | rule and support check | 65 | +0.50 | [+0.27, +0.70] | 75 % | 18 of 22 | 12 of 43 |
| judge, citations correct | all answers | extra: support check, spread markers | 65 | +0.22 | [-0.03, +0.45] | 65 % | 11 of 22 | 12 of 43 |
| judge, citations correct | all answers | extra: rule and support check, spread markers | 65 | +0.50 | [+0.27, +0.70] | 75 % | 18 of 22 | 12 of 43 |
| judge, citations correct | with a checked sentence | for scale: no to every answer with something to check | 25 | n/a | undefined (one rater gave the same answer for every item) | 44 % | 11 of 11 | 14 of 14 |
| judge, citations correct | with a checked sentence | citation rule alone | 25 | n/a | undefined (one rater gave the same answer for every item) | 56 % | 0 of 11 | 0 of 14 |
| judge, citations correct | with a checked sentence | support check alone | 25 | +0.13 | [+0.04, +0.38] | 52 % | 11 of 11 | 12 of 14 |
| judge, citations correct | with a checked sentence | rule and support check | 25 | +0.13 | [+0.04, +0.38] | 52 % | 11 of 11 | 12 of 14 |
| judge, citations correct | with a checked sentence | extra: support check, spread markers | 25 | +0.13 | [+0.04, +0.38] | 52 % | 11 of 11 | 12 of 14 |
| judge, citations correct | with a checked sentence | extra: rule and support check, spread markers | 25 | +0.13 | [+0.04, +0.38] | 52 % | 11 of 11 | 12 of 14 |
| Claude, citations correct | all answers | for scale: no to every answer with something to check | 12 | +0.80 | [+0.33, +1.00] | 92 % | 3 of 4 | 0 of 8 |
| Claude, citations correct | all answers | citation rule alone | 12 | +0.31 | [+0.17, +1.00] | 75 % | 1 of 4 | 0 of 8 |
| Claude, citations correct | all answers | support check alone | 12 | +0.80 | [+0.33, +1.00] | 92 % | 3 of 4 | 0 of 8 |
| Claude, citations correct | all answers | rule and support check | 12 | +1.00 | [+1.00, +1.00] | 100 % | 4 of 4 | 0 of 8 |
| Claude, citations correct | all answers | extra: support check, spread markers | 12 | +0.80 | [+0.33, +1.00] | 92 % | 3 of 4 | 0 of 8 |
| Claude, citations correct | all answers | extra: rule and support check, spread markers | 12 | +1.00 | [+1.00, +1.00] | 100 % | 4 of 4 | 0 of 8 |
| Claude, citations correct | with a checked sentence | for scale: no to every answer with something to check | 3 | n/a | undefined (both raters gave the same answer for every item) | 100 % | 3 of 3 | 0 of 0 |
| Claude, citations correct | with a checked sentence | citation rule alone | 3 | n/a | undefined (both raters gave the same answer for every item) | 0 % | 0 of 3 | 0 of 0 |
| Claude, citations correct | with a checked sentence | support check alone | 3 | n/a | undefined (both raters gave the same answer for every item) | 100 % | 3 of 3 | 0 of 0 |
| Claude, citations correct | with a checked sentence | rule and support check | 3 | n/a | undefined (both raters gave the same answer for every item) | 100 % | 3 of 3 | 0 of 0 |
| Claude, citations correct | with a checked sentence | extra: support check, spread markers | 3 | n/a | undefined (both raters gave the same answer for every item) | 100 % | 3 of 3 | 0 of 0 |
| Claude, citations correct | with a checked sentence | extra: rule and support check, spread markers | 3 | n/a | undefined (both raters gave the same answer for every item) | 100 % | 3 of 3 | 0 of 0 |

### Close calls

0 of 25 checked sentences were close calls (0 %). On the answers that hold one, the check and the judge gave the same verdict on 0 of 0.

Details:
- Close call: the two highest class probabilities are less than 0.1 apart.
- Of the 0 close calls, 0 were labelled supported. In 0, entailment is one of the two close classes, so a small change could flip pass and fail.
- The judge gives one verdict per answer, not per sentence. Agreement below compares the check's answer verdict with the judge's faithful.
- Answers with at least one close call: 0. Same verdict: 0 of 0.
- Answers with a checked sentence and no close call: 25. Same verdict: 12 of 25.
- Answers whose only checked sentence is a close call: 0. Same verdict: 0 of 0.

No close calls.

### Every answer with a checked sentence

One row per answer, so any number above can be traced to its questions.

Details:

| Question | Checked | Supported | Close | Skipped (no number) | Rule status | Judge faithful | Judge citations | Claude faithful | ms |
|---|---|---|---|---|---|---|---|---|---|
| q001 | 1 | 0 | 0 | 0 | `ok` | yes | yes | - | 97 |
| q002 | 1 | 0 | 0 | 0 | `ok` | yes | yes | - | 226 |
| q003 | 1 | 1 | 0 | 0 | `ok` | yes | yes | - | 300 |
| q004 | 1 | 0 | 0 | 0 | `ok` | yes | yes | - | 517 |
| q005 | 1 | 0 | 0 | 0 | `ok` | yes | no | - | 1086 |
| q006 | 1 | 0 | 0 | 0 | `ok` | yes | yes | - | 271 |
| q008 | 1 | 0 | 0 | 0 | `ok` | yes | yes | - | 121 |
| q011 | 1 | 0 | 0 | 0 | `ok` | no | no | no | 214 |
| q014 | 1 | 0 | 0 | 0 | `ok` | yes | yes | - | 630 |
| q015 | 1 | 0 | 0 | 0 | `ok` | yes | yes | yes | 727 |
| q016 | 1 | 0 | 0 | 0 | `ok` | yes | yes | - | 602 |
| q017 | 1 | 0 | 0 | 0 | `ok` | no | yes | - | 258 |
| q018 | 1 | 0 | 0 | 0 | `ok` | no | no | - | 659 |
| q019 | 1 | 0 | 0 | 0 | `ok` | no | no | - | 365 |
| q020 | 1 | 1 | 0 | 0 | `ok` | yes | yes | - | 257 |
| q021 | 1 | 0 | 0 | 0 | `ok` | yes | no | - | 1078 |
| q022 | 1 | 0 | 0 | 0 | `ok` | no | yes | - | 112 |
| q023 | 1 | 0 | 0 | 1 | `ok` | no | no | - | 715 |
| q024 | 1 | 0 | 0 | 4 | `ok` | no | no | - | 800 |
| q032 | 1 | 0 | 0 | 0 | `ok` | no | no | - | 114 |
| q033 | 1 | 0 | 0 | 0 | `ok` | no | no | - | 499 |
| q034 | 1 | 0 | 0 | 0 | `ok` | yes | yes | - | 187 |
| q036 | 1 | 0 | 0 | 0 | `ok` | yes | no | - | 208 |
| q059 | 1 | 0 | 0 | 0 | `ok` | no | no | - | 229 |
| q064 | 1 | 0 | 0 | 0 | `ok` | yes | yes | no | 230 |

## Run `v2_qwen3-0.6b`

Answer model `ollama:qwen3:0.6b`, 65 answers.

### Which sentences the check reads

The check read 77 of 169 sentences. Skipped although the judge's instructions count them as cited, because their source numbers stand only at the end of the paragraph: 58.

Details:

| Sentences | Count | Answers with at least one |
|---|---|---|
| Carry a source number: checked | 77 | 35 |
| No number, only the paragraph's last sentence has one: skipped (the judge's instructions count it) | 58 | 18 |
| No number, an earlier sentence of the paragraph has one: skipped | 13 | 7 |
| No number anywhere in the paragraph: skipped | 21 | 9 |
| All sentences except the fixed not-covered one | 169 | 43 |
| The fixed "not covered" sentence: skipped by design | 35 | 31 |

- Checked sentences with no chunk to read (number outside the evidence): 4.
- Copying the end numbers onto the 58 skipped sentences changes the check's pass or fail on 0 of 18 affected answers.
- Chunk and sentence pairs scored: 102 in all, median 3 per answer with a checked sentence, most 6.

### Very short answers

0 of 77 checked sentences have fewer than 4 words, and the check found 0 of them supported. It never sees the question, so a bare number or a one-word reply gives it little to judge.

Details:
- Answers that hold such a sentence: none.

| Checked answers | Answers | Same verdict as the judge | Kappa | Unfaithful caught | Faithful rejected |
|---|---|---|---|---|---|
| holds a very short sentence | 0 | 0 of 0 | n/a | 0 of 0 | 0 of 0 |
| only longer sentences | 35 | 25 of 35 | -0.05 | 25 of 26 | 9 of 9 |

### Answers

All cited sentences were supported in 1 of 35 answers that had one. 30 answers had nothing to check.

Details:
- Answers with a checked sentence: 35. All cited sentences supported: 1.
- Over all 65 answers, counting nothing to check as a pass: 31.
- Sentences: 6 of 77 checked sentences supported. The others: "neutral" (the chunk neither implies nor denies it) 64, "contradiction" 3, no chunk to read 4.

| Method | Passes, all answers | Passes, checked |
|---|---|---|
| for scale: no to every answer with something to check | 30 of 65 | 0 of 35 |
| citation rule alone | 61 of 65 | 33 of 35 |
| support check alone | 31 of 65 | 1 of 35 |
| rule and support check | 29 of 65 | 1 of 35 |
| extra: support check, spread markers | 31 of 65 | 1 of 35 |
| extra: rule and support check, spread markers | 29 of 65 | 1 of 35 |

| Rater says yes | All answers | Checked |
|---|---|---|
| judge, faithful | 29 of 65 | 9 of 35 |
| Claude, faithful | 8 of 13 | 1 of 6 |
| judge, citations correct | 28 of 65 | 8 of 35 |
| Claude, citations correct | 7 of 13 | 0 of 6 |

Answers with nothing to check, by citation-rule status (the check passes all of them):

| Status | Answers | Answerable questions | Judge: faithful | Judge: not faithful |
|---|---|---|---|---|
| `no_markers` | 2 | 1 | 1 | 1 |
| `not_covered` | 28 | 16 | 19 | 9 |

- The judge calls these answers unfaithful although they hold only the fixed "not covered" sentence, which its own instructions count as faithful: q004, q008, q009, q031, q036. The check and the rule pass them, so they lower both in the all-answers comparison.

### Time per answer

When the check had something to read it took 680 ms for the middle answer and 1259 ms for the slow case (90th percentile: nine in ten were faster).

Details:

| What | Answers | Median ms | 90th percentile ms | Longest ms |
|---|---|---|---|---|
| support check, answers with a checked sentence | 35 | 679.8 | 1259.2 | 1615.6 |
| support check, all answers | 65 | 244.8 | 1096.9 | 1615.6 |
| extra: spread markers, answers with a checked sentence | 35 | 1419.1 | 3876.2 | 9536.3 |
| citation rule alone, all answers | 65 | 0.092 | 0.157 | 0.192 |

- An answer with nothing to check returns without running the model, so the "all answers" median is low when many answers have nothing to check.

### Agreement with the judge and Claude

Claude rated 13 of these answers, 6 of them with a checked sentence, so every number against Claude rests on very few answers.

Details, against the planned reference (faithful):

| Rater | Answers | Method | n | Kappa | 95 % range | Same verdict | Rater's no caught | Rater's yes rejected |
|---|---|---|---|---|---|---|---|---|
| judge, faithful | all answers | for scale: no to every answer with something to check | 65 | +0.41 | [+0.20, +0.63] | 71 % | 26 of 36 | 9 of 29 |
| judge, faithful | all answers | citation rule alone | 65 | +0.04 | [-0.06, +0.16] | 48 % | 3 of 36 | 1 of 29 |
| judge, faithful | all answers | support check alone | 65 | +0.38 | [+0.16, +0.60] | 69 % | 25 of 36 | 9 of 29 |
| judge, faithful | all answers | rule and support check | 65 | +0.38 | [+0.15, +0.60] | 69 % | 26 of 36 | 10 of 29 |
| judge, faithful | all answers | extra: support check, spread markers | 65 | +0.38 | [+0.16, +0.60] | 69 % | 25 of 36 | 9 of 29 |
| judge, faithful | all answers | extra: rule and support check, spread markers | 65 | +0.38 | [+0.15, +0.60] | 69 % | 26 of 36 | 10 of 29 |
| judge, faithful | with a checked sentence | for scale: no to every answer with something to check | 35 | n/a | undefined (one rater gave the same answer for every item) | 74 % | 26 of 26 | 9 of 9 |
| judge, faithful | with a checked sentence | citation rule alone | 35 | +0.04 | [+0.01, +0.13] | 31 % | 2 of 26 | 0 of 9 |
| judge, faithful | with a checked sentence | support check alone | 35 | -0.05 | [-0.16, -0.05] | 71 % | 25 of 26 | 9 of 9 |
| judge, faithful | with a checked sentence | rule and support check | 35 | -0.05 | [-0.16, -0.05] | 71 % | 25 of 26 | 9 of 9 |
| judge, faithful | with a checked sentence | extra: support check, spread markers | 35 | -0.05 | [-0.16, -0.05] | 71 % | 25 of 26 | 9 of 9 |
| judge, faithful | with a checked sentence | extra: rule and support check, spread markers | 35 | -0.05 | [-0.16, -0.05] | 71 % | 25 of 26 | 9 of 9 |
| Claude, faithful | all answers | for scale: no to every answer with something to check | 13 | +0.84 | [+0.52, +1.00] | 92 % | 5 of 5 | 1 of 8 |
| Claude, faithful | all answers | citation rule alone | 13 | -0.15 | [-0.44, -0.11] | 54 % | 0 of 5 | 1 of 8 |
| Claude, faithful | all answers | support check alone | 13 | +0.84 | [+0.52, +1.00] | 92 % | 5 of 5 | 1 of 8 |
| Claude, faithful | all answers | rule and support check | 13 | +0.70 | [+0.32, +1.00] | 85 % | 5 of 5 | 2 of 8 |
| Claude, faithful | all answers | extra: support check, spread markers | 13 | +0.84 | [+0.52, +1.00] | 92 % | 5 of 5 | 1 of 8 |
| Claude, faithful | all answers | extra: rule and support check, spread markers | 13 | +0.70 | [+0.32, +1.00] | 85 % | 5 of 5 | 2 of 8 |
| Claude, faithful | with a checked sentence | for scale: no to every answer with something to check | 6 | n/a | undefined (one rater gave the same answer for every item) | 83 % | 5 of 5 | 1 of 1 |
| Claude, faithful | with a checked sentence | citation rule alone | 6 | n/a | undefined (one rater gave the same answer for every item) | 17 % | 0 of 5 | 0 of 1 |
| Claude, faithful | with a checked sentence | support check alone | 6 | n/a | undefined (one rater gave the same answer for every item) | 83 % | 5 of 5 | 1 of 1 |
| Claude, faithful | with a checked sentence | rule and support check | 6 | n/a | undefined (one rater gave the same answer for every item) | 83 % | 5 of 5 | 1 of 1 |
| Claude, faithful | with a checked sentence | extra: support check, spread markers | 6 | n/a | undefined (one rater gave the same answer for every item) | 83 % | 5 of 5 | 1 of 1 |
| Claude, faithful | with a checked sentence | extra: rule and support check, spread markers | 6 | n/a | undefined (one rater gave the same answer for every item) | 83 % | 5 of 5 | 1 of 1 |

- For scale, the judge against Claude on faithful over the 13 rated answers: kappa +0.70, range [+0.31, +1.00], same verdict 85 %.

Details, extra comparison against citations correct:

| Rater | Answers | Method | n | Kappa | 95 % range | Same verdict | Rater's no caught | Rater's yes rejected |
|---|---|---|---|---|---|---|---|---|
| judge, citations correct | all answers | for scale: no to every answer with something to check | 65 | +0.44 | [+0.23, +0.66] | 72 % | 27 of 37 | 8 of 28 |
| judge, citations correct | all answers | citation rule alone | 65 | +0.04 | [-0.06, +0.15] | 46 % | 3 of 37 | 1 of 28 |
| judge, citations correct | all answers | support check alone | 65 | +0.41 | [+0.19, +0.63] | 71 % | 26 of 37 | 8 of 28 |
| judge, citations correct | all answers | rule and support check | 65 | +0.41 | [+0.18, +0.63] | 71 % | 27 of 37 | 9 of 28 |
| judge, citations correct | all answers | extra: support check, spread markers | 65 | +0.41 | [+0.19, +0.63] | 71 % | 26 of 37 | 8 of 28 |
| judge, citations correct | all answers | extra: rule and support check, spread markers | 65 | +0.41 | [+0.18, +0.63] | 71 % | 27 of 37 | 9 of 28 |
| judge, citations correct | with a checked sentence | for scale: no to every answer with something to check | 35 | n/a | undefined (one rater gave the same answer for every item) | 77 % | 27 of 27 | 8 of 8 |
| judge, citations correct | with a checked sentence | citation rule alone | 35 | +0.04 | [+0.01, +0.11] | 29 % | 2 of 27 | 0 of 8 |
| judge, citations correct | with a checked sentence | support check alone | 35 | -0.05 | [-0.16, -0.05] | 74 % | 26 of 27 | 8 of 8 |
| judge, citations correct | with a checked sentence | rule and support check | 35 | -0.05 | [-0.16, -0.05] | 74 % | 26 of 27 | 8 of 8 |
| judge, citations correct | with a checked sentence | extra: support check, spread markers | 35 | -0.05 | [-0.16, -0.05] | 74 % | 26 of 27 | 8 of 8 |
| judge, citations correct | with a checked sentence | extra: rule and support check, spread markers | 35 | -0.05 | [-0.16, -0.05] | 74 % | 26 of 27 | 8 of 8 |
| Claude, citations correct | all answers | for scale: no to every answer with something to check | 13 | +1.00 | [+1.00, +1.00] | 100 % | 6 of 6 | 0 of 7 |
| Claude, citations correct | all answers | citation rule alone | 13 | -0.15 | [-0.44, -0.13] | 46 % | 0 of 6 | 1 of 7 |
| Claude, citations correct | all answers | support check alone | 13 | +1.00 | [+1.00, +1.00] | 100 % | 6 of 6 | 0 of 7 |
| Claude, citations correct | all answers | rule and support check | 13 | +0.85 | [+0.52, +1.00] | 92 % | 6 of 6 | 1 of 7 |
| Claude, citations correct | all answers | extra: support check, spread markers | 13 | +1.00 | [+1.00, +1.00] | 100 % | 6 of 6 | 0 of 7 |
| Claude, citations correct | all answers | extra: rule and support check, spread markers | 13 | +0.85 | [+0.52, +1.00] | 92 % | 6 of 6 | 1 of 7 |
| Claude, citations correct | with a checked sentence | for scale: no to every answer with something to check | 6 | n/a | undefined (both raters gave the same answer for every item) | 100 % | 6 of 6 | 0 of 0 |
| Claude, citations correct | with a checked sentence | citation rule alone | 6 | n/a | undefined (both raters gave the same answer for every item) | 0 % | 0 of 6 | 0 of 0 |
| Claude, citations correct | with a checked sentence | support check alone | 6 | n/a | undefined (both raters gave the same answer for every item) | 100 % | 6 of 6 | 0 of 0 |
| Claude, citations correct | with a checked sentence | rule and support check | 6 | n/a | undefined (both raters gave the same answer for every item) | 100 % | 6 of 6 | 0 of 0 |
| Claude, citations correct | with a checked sentence | extra: support check, spread markers | 6 | n/a | undefined (both raters gave the same answer for every item) | 100 % | 6 of 6 | 0 of 0 |
| Claude, citations correct | with a checked sentence | extra: rule and support check, spread markers | 6 | n/a | undefined (both raters gave the same answer for every item) | 100 % | 6 of 6 | 0 of 0 |

### Close calls

1 of 73 checked sentences were close calls (1 %). On the answers that hold one, the check and the judge gave the same verdict on 1 of 1.

Details:
- Close call: the two highest class probabilities are less than 0.1 apart.
- Of the 1 close calls, 1 were labelled supported. In 1, entailment is one of the two close classes, so a small change could flip pass and fail.
- The judge gives one verdict per answer, not per sentence. Agreement below compares the check's answer verdict with the judge's faithful.
- Answers with at least one close call: 1. Same verdict: 1 of 1.
- Answers with a checked sentence and no close call: 34. Same verdict: 24 of 34.
- Answers whose only checked sentence is a close call: 0. Same verdict: 0 of 0.

| Question | Checked sentences | Close calls | Check passes | Judge: faithful |
|---|---|---|---|---|
| q056 | 4 | 1 | no | no |

### Every answer with a checked sentence

One row per answer, so any number above can be traced to its questions.

Details:

| Question | Checked | Supported | Close | Skipped (no number) | Rule status | Judge faithful | Judge citations | Claude faithful | ms |
|---|---|---|---|---|---|---|---|---|---|
| q001 | 3 | 3 | 0 | 0 | `ok` | no | no | - | 251 |
| q002 | 1 | 0 | 0 | 2 | `ok` | no | no | - | 225 |
| q003 | 2 | 1 | 0 | 3 | `ok` | no | no | no | 367 |
| q005 | 1 | 0 | 0 | 2 | `ok` | no | no | - | 195 |
| q010 | 2 | 0 | 0 | 0 | `ok` | no | no | - | 1175 |
| q011 | 4 | 0 | 0 | 3 | `ok` | yes | yes | - | 851 |
| q012 | 5 | 0 | 0 | 0 | `bad_marker` | no | no | - | 483 |
| q013 | 1 | 0 | 0 | 3 | `ok` | no | no | yes | 854 |
| q014 | 3 | 0 | 0 | 2 | `ok` | yes | yes | - | 764 |
| q016 | 1 | 0 | 0 | 2 | `ok` | yes | yes | - | 357 |
| q018 | 4 | 0 | 0 | 0 | `ok` | no | no | no | 975 |
| q019 | 4 | 0 | 0 | 0 | `bad_marker` | no | no | - | 533 |
| q020 | 1 | 0 | 0 | 3 | `ok` | yes | yes | - | 484 |
| q021 | 1 | 0 | 0 | 0 | `ok` | no | no | - | 906 |
| q023 | 4 | 0 | 0 | 3 | `ok` | yes | no | - | 1101 |
| q024 | 3 | 0 | 0 | 1 | `ok` | no | no | - | 1091 |
| q025 | 1 | 0 | 0 | 0 | `ok` | no | no | - | 1616 |
| q027 | 3 | 0 | 0 | 1 | `ok` | no | no | - | 1520 |
| q032 | 1 | 0 | 0 | 3 | `ok` | yes | yes | - | 544 |
| q035 | 1 | 0 | 0 | 3 | `ok` | no | no | - | 680 |
| q037 | 1 | 0 | 0 | 3 | `ok` | yes | yes | - | 461 |
| q038 | 1 | 0 | 0 | 4 | `ok` | no | no | no | 245 |
| q039 | 4 | 0 | 0 | 1 | `ok` | no | no | - | 1020 |
| q040 | 1 | 0 | 0 | 1 | `ok` | no | no | - | 262 |
| q041 | 1 | 0 | 0 | 4 | `ok` | yes | yes | - | 646 |
| q042 | 1 | 0 | 0 | 6 | `ok` | yes | yes | - | 688 |
| q043 | 3 | 0 | 0 | 2 | `ok` | no | no | no | 886 |
| q045 | 1 | 0 | 0 | 6 | `ok` | no | no | - | 371 |
| q047 | 1 | 0 | 0 | 3 | `ok` | no | no | - | 573 |
| q048 | 1 | 0 | 0 | 4 | `ok` | no | no | - | 297 |
| q054 | 5 | 1 | 0 | 0 | `ok` | no | no | no | 1316 |
| q056 | 4 | 1 | 1 | 1 | `ok` | no | no | - | 1165 |
| q057 | 1 | 0 | 0 | 4 | `ok` | no | no | - | 641 |
| q058 | 1 | 0 | 0 | 2 | `ok` | no | no | - | 767 |
| q059 | 5 | 0 | 0 | 0 | `ok` | no | no | - | 1566 |
