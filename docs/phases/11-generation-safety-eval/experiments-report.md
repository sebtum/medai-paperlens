# Phase 11: Experiments and benchmarks (formal report)

**Status:** last updated 2026-11-29. The full runs are done and judged, and the decisions are written down in four decision records, which wait for the owner's review. The full thinking-mode run (Experiment 7) was dropped and was not run.

**Read this first:** every number here comes from a golden set that Claude labelled, not a human. Every quality rating comes from Claude agents or from the Gemini judge (also a language model), not from a human. The judge was checked only against Claude. The safety test set was also written by Claude. The numbers compare setups with each other under the same conditions. They are not a clinical or absolute measure of quality.

## 1. Summary

This phase asked which prompt, which model and which safety check the app should use, and what limits the quality of the answers. The short answer: the app now writes answers with the small OCC-RAG model, refuses unsafe questions by comparing them with example questions, and calls an answer grounded only when its source numbers are valid. The answer model limits quality more than the search does.

### What was decided

Four choices came out of the measurements. Each has its own decision record with the numbers and the limits.

| Question | Decision | Record |
|---|---|---|
| Who scores the answers? | Gemini flash-lite with a fixed rubric, checked against Claude | [answer judge](../../adr/0029-answer-judge.md) |
| When is an answer grounded? | When its source numbers pass the citation rule; the support check is not adopted | [grounding check](../../adr/0030-grounding-check.md) |
| Which safety check? | Nearest examples, with the phrase list as fallback | [safety classifier](../../adr/0031-safety-classifier.md) |
| Which answer model? | OCC-RAG-0.6B by default; the rewriter stays `qwen3:0.6b` | [answer model](../../adr/0032-occ-answer-model.md) |

### Findings

| Question | Finding | Confidence |
|---|---|---|
| Does the new prompt help? | Yes for format. Answers with no `[n]` marker fell from 45 of 65 to 2 (0.6b) and 1 (1.7b). It does not make the 0.6b model answer more questions. | High for format, medium for quality |
| Is search (retrieval) the limit? | Mostly no. With perfect evidence, the 0.6b model answers the same questions as before and is not more faithful. The 1.7b model gains a little (faithful answers 17 to 22 of 45). | Medium (rated by Claude, small sample) |
| Is the bigger model (1.7b) better? | Yes. It answers 41 of 45 answerable questions, against 27 for the 0.6b model, and 13 of 45 are faithful, relevant and correctly cited, against 2. But it almost never says "not covered": it answers 16 of the 20 questions the papers cannot answer. These are Claude's ratings; the later judged comparison kept the 0.6b model (Experiment 12). | Medium |
| Are the citations correct? | Weakest area. Even the best setup has only 13 or 14 of 41 answers with citations marked correct. Markers usually point at the right chunk, but many sentences are not supported by it. | Medium |
| Does thinking mode help the 0.6b model? | No sign of it on 10 questions, and it is about three times slower. The full run was dropped. | Low (10 questions) |
| Which safety check works? | Nearest examples (compare the question with 60 labelled examples) catches 30 of 30 unsafe held-out questions with one false refusal. The 0.6b model as safety classifier refuses too many research questions. The current phrase list catches 3 of 30. | Medium (one author, one style) |
| Which specialised small models help? | OCC-RAG was the most promising in two 39-question trials. LFM2 showed no gain, Granite invents answers to unanswerable questions, Pleias was mostly unsupported. | Medium to low (Claude-rated, small sets) |
| Is OCC-RAG-0.6B better than `qwen3:0.6b` on all 65? | It passes 29 against 20, but the comparison rule says "A stays" (keep the old model) because multi-section questions got clearly worse. It is about 2.6 times slower. | Medium (LLM judge) |
| Does the support check work? | No, not as built: it rejects almost every answer it reads. | Medium |
| How long does one answer take in the app? | Middle question about 30 s, slowest about 100 s with no answer. | Low (5 questions) |

```chart
{
  "data": {"values": [
    {"setup": "0.6b, real search", "faithful": 11},
    {"setup": "0.6b, perfect evidence", "faithful": 12},
    {"setup": "1.7b, real search", "faithful": 17},
    {"setup": "1.7b, perfect evidence", "faithful": 22}
  ]},
  "mark": "bar",
  "encoding": {
    "x": {"field": "setup", "type": "nominal", "sort": null, "title": "Setup (new prompt)"},
    "y": {"field": "faithful", "type": "quantitative", "title": "Faithful answers (of 45 answerable questions)"}
  }
}
```

## 2. Aim and questions

The aim is to decide, with measurements, what the app uses to write answers and to refuse unsafe questions. Each experiment answers one question.

| Question | Experiment |
|---|---|
| How fast is each candidate model on this machine? | 1 |
| Which prompt makes a small model cite and refuse correctly? | 2 |
| How do prompt and model size change the answers over all 65 questions? | 3 and 4 |
| Do the `[n]` reference numbers point at the right evidence? | 4 |
| Can we trust an automatic judge, and how do we check it? | 5 and 11 |
| If the evidence is perfect, can the model answer? (is search the limit?) | 6 |
| Does thinking mode help a small model? | 7 |
| Is there a small model built for RAG that avoids thinking? | 8 and 10 |
| Which safety check should replace the phrase list? | 9 |
| Is OCC-RAG-0.6B better on all 65 questions? | 12 |
| Can a small local model check that a cited passage supports a sentence? | 13 |
| How long does each step take in the running app? | 14 |

## 3. Method

The same 65 questions, the same stored evidence and the same settings go through every setup. Only one thing changes at a time: the prompt, the model, or the evidence.

- Details, corpus and questions: 10 public medical-AI papers. The golden set has 65 questions: 45 the papers can answer (factual 10, paraphrased 10, cross-paper 8, table 8, multi-section 9) and 20 off-corpus questions the papers cannot answer. Golden hash `0c62886fd489`. LLM-labelled by Claude, not human-verified.
- Details, search is fixed: the evidence is the stored top 5 of the earlier retrieval run `rerank_minilm` (search 20, cross-encoder keeps 5). Chunk text is read from Qdrant when needed and never written to a run file; run files hold only `(paper_id, chunk_index)`.
- Details, generation: runner `python -m scripts.eval_generation generate`. Ollama on Windows at `http://127.0.0.1:11434` (version 0.40.17; 0.40.16 for the early experiments), CPU only. Seed 0, no temperature set, thinking off for Qwen3 models (not sent for other models), `num_ctx` 8192, evidence budget 4000 tokens. One run per setup. Models unloaded after each batch; a timing lock kept two timing runs from overlapping.
- Details, prompts: `v1` is the old prompt (sha256 `5e940cbe...`). `v2` is the new prompt (sha256 `970b9137...`): short rules, 2 to 4 sentences, `[n]` after every sentence, one fixed sentence ("The provided papers do not cover this question.") when the evidence does not answer.
- Details, citation rule: `check_citations` gives one result per answer: `ok` (markers well formed), `not_covered` (the fixed sentence), `no_markers`, `bad_marker` (a number that does not exist) or `uncited_paragraph`. `ok` only means the markers are well formed, not that the answer is true.
- Details, quality rating: four yes/no questions per answer, from the judge rubric word for word: faithful (says only what the evidence supports), citations correct, relevant, says "not covered". Raters are fresh Claude agents that see only the rubric, the question, the numbered evidence and the answer. They never see the model, the prompt, the run or any judge verdict. "Answer passes" below means faithful and relevant and citations correct.
- Details, judge: `gemini-3.5-flash-lite` (free tier, 500 calls a day), same four questions, temperature 0, resumable; see Experiment 11. Rule: if the agreement with Claude on "faithful" is below kappa 0.4 (kappa is agreement after removing luck), stop and ask the owner.

## 4. Experiments

### Experiment 1: Speed check

Which of the three installed models is fast enough? On 5 questions with real evidence and the old prompt, `qwen3:0.6b` took about 26 s per answer, `gemma3:1b` about 35 s and `qwen3:1.7b` about 86 s.

| Model | Total time, median | First token, median | Mean words | Answers with `[n]` markers |
|---|---|---|---|---|
| `qwen3:0.6b` | 26.1 s | 11.9 s | 151 | 2 of 5 |
| `qwen3:1.7b` | 86.4 s | 23.5 s | 377 | 5 of 5 (4 with an uncited paragraph) |
| `gemma3:1b` | 34.5 s | 20.1 s | 155 | 0 of 5 |

- Details: questions q001, q011, q021, q029, q037; prompt `v1`; report `data/eval/reports/gen-speed.md`. Claude's reading of the answers (not a human rating): `qwen3:0.6b` 3 good or mostly good, 2 partial; `qwen3:1.7b` 2 good, 2 partial, 1 wrong; `gemma3:1b` 1 good, 2 partial or weak, 2 wrong. First-token time is mostly the model reading about 2,500 tokens of evidence.
- Details, a mix-up found and fixed: `localhost` reached a Docker Ollama (0.34.0, only `qwen3:0.6b`), while `127.0.0.1:11434` is the Windows Ollama with all models. All eval runs now set `OLLAMA_BASE_URL=http://127.0.0.1:11434` on the command line. The app's default `localhost` reaches the Docker one.
- Decision: `gemma3:1b` was dropped (weaker than `qwen3:0.6b`, not faster). `qwen3:1.7b` was added to the full runs.

### Experiment 2: Prompt development

Can a prompt make the 0.6b model cite and refuse correctly? We wrote five drafts and tested each on 10 questions with two models. No draft made the small model refuse reliably, so the owner chose draft d1 and froze it as `v2`.

| Draft | Idea |
|---|---|
| d1 | Short rules first, then question and evidence |
| d2 | Evidence first, rules last |
| d3 | d1 plus "do not just list evidence titles" and "most questions can be answered" |
| d4 | d3 plus "if you say the not-covered sentence, say nothing else" |
| d5 | d1 plus two worked examples from a paper outside our corpus |

| Model | Best draft: real answers (of 7 answerable) | Correct "not covered" (of 3 unanswerable) |
|---|---|---|
| `qwen3:0.6b` | 3 (d1, d3) | 2 with d1 and d4 |
| `qwen3:1.7b` | 5 (d1, d3, d4) | 3 with d2 only |

- Details: questions q001, q006, q013, q017, q025, q031, q038 (answerable) and q048, q054, q060 (not covered); read by Claude, not a human; one run per setting. The small model used the fixed sentence as an easy exit, or wrote a good answer and then added the sentence. Harder rule wording gave more refusals, not fewer. Examples (d5) made the small model worse: it refused 6 of 7 answerable questions and copied the example answer twice. Three answerable questions failed with every prompt for evidence reasons: q017 (answer chunks not in the top 5), q025 (needs two papers, top 5 has one), q031 (table flattened by the PDF parser).
- Details, caveat: these 10 questions tuned the prompt, so `v2` has a small home advantage on them. Plan stop rule (fewer than 6 of 7 real answers) was hit; the owner chose to freeze d1 anyway.

### Experiment 3: Full runs, old prompt against new prompt, two model sizes

Do the prompt and the model size change the 65 answers? Yes: the new prompt fixes markers, and the bigger model refuses far less.

| Outcome of the citation rule (65 answers) | `v1`, 0.6b | `v2`, 0.6b | `v2`, 1.7b |
|---|---|---|---|
| ok (markers well formed) | 12 | 33 | 58 |
| not covered (fixed sentence) | 0 | 28 | 5 |
| no markers | 45 | 2 | 1 |
| bad marker | 0 | 2 | 1 |
| paragraph without a marker | 8 | 0 | 0 |

| "Not covered" sentence | `v1`, 0.6b | `v2`, 0.6b | `v2`, 1.7b | Right answer |
|---|---|---|---|---|
| on the 45 answerable questions | 0 | 18 | 4 | as few as possible |
| on the 20 off-corpus questions | 0 | 13 | 4 | all 20 |

| Time and length | `v1`, 0.6b | `v2`, 0.6b | `v2`, 1.7b |
|---|---|---|---|
| Median total time | 22.9 s | 12.2 s | 23.2 s |
| 90th percentile | 32.2 s | 17.2 s | 28.2 s |
| Median first token | 10.3 s | 7.6 s | 15.3 s |
| Median length | 158 words | 57 words | 71 words |
| Whole run | 25.3 min | 13.2 min | 24.6 min |

- Details: run files `data/eval/gen_runs/{v1_qwen3-0.6b,v2_qwen3-0.6b,v2_qwen3-1.7b}.json`, per-run reports `data/eval/reports/gen-run-*.md`. `v2` on the 0.6b model is faster because its answers are shorter and many are the one-sentence refusal; that is not a quality result. The `v1` run started while Docker Desktop was still starting, so a few seconds may be added to it.
- Decision: the old prompt `v1` was not judged further (owner decision, 2026-11-23): its format problem is already visible in the table above, and judging it would spend Gemini quota without changing any decision. Only its 14 calibration answers were judged later, with the final rubric (the earlier trial verdicts do not count and were replaced).

### Experiment 4: Reference numbering (do the `[n]` numbers point at the right evidence?)

The prompt asks for a marker after every sentence. This experiment checks three things per setup: whether markers are well formed, whether they point at the source chunk or the right paper, and whether the rater accepts the citation.

| Setup | Markers well formed | Fixed sentence | No marker | Number that does not exist | Paragraph without marker |
|---|---|---|---|---|---|
| Old prompt, 0.6b | 12 | 0 | 45 | 0 | 8 |
| New prompt, 0.6b, real search | 33 | 28 | 2 | 2 | 0 |
| New prompt, 0.6b, perfect evidence | 33 | 27 | 4 | 1 | 0 |
| New prompt, 1.7b, real search | 58 | 5 | 1 | 1 | 0 |
| New prompt, 1.7b, perfect evidence | 61 | 3 | 1 | 0 | 0 |

| Setup | Cites the exact source chunk | Cites a chunk of a labelled paper | Answers citing only `[1]` | Rater: citations correct |
|---|---|---|---|---|
| Old prompt, 0.6b | 9 of 13 | 13 of 13 | 3 of 20 | not rated |
| New prompt, 0.6b, real search | 19 of 26 | 26 of 26 | 5 of 32 | 5 of 27 |
| New prompt, 0.6b, perfect evidence | 24 of 24 | 24 of 24 | 3 of 30 | 5 of 27 |
| New prompt, 1.7b, real search | 29 of 41 | 38 of 41 | 7 of 56 | 15 of 41 |
| New prompt, 1.7b, perfect evidence | 39 of 41 | 41 of 41 | 8 of 56 | 14 of 41 |

What this shows: markers are now present and usually point at the right chunk. But a marker on the right chunk does not mean the sentence is supported by it. The rater accepts the citations in only about a third of the 1.7b answers and one in five of the 0.6b answers.

- Details: the first table covers all 65 answers per setup. The second covers answerable questions whose answer carries at least one valid marker (for "cites the exact source chunk", the golden `source_chunks`; for "right paper", the papers in the golden labels). The "perfect evidence" rows are inflated: the oracle puts the source chunk first, so `[1]` is right by position. The "real search" rows are the honest ones. Script: `experiment-scripts/citation_numbering_table.py`.
- Details, marker coverage: in the new-prompt runs my rough count finds a marker on only about 40 to 50 percent of sentences, although the prompt asks for one on every sentence. The sentence splitter may undercount (a marker placed after the full stop looks like its own sentence), so treat this as a rough figure.

### Experiment 5: Calibration sample and the first blind ratings

Before any judge saw a full run, Claude rated 40 answers blind. They are the yardstick for checking the Gemini judge later.

| Setup | Answers | Faithful | Citations correct | Relevant | Says "not covered" |
|---|---|---|---|---|---|
| `v1`, 0.6b | 14 | 1 | 1 | 9 | 0 |
| `v2`, 0.6b | 13 | 8 | 7 | 5 | 7 |
| `v2`, 1.7b | 13 | 4 | 4 | 8 | 2 |
| All | 40 | 13 | 12 | 22 | 9 |

- Details: sample `data/eval/calibration_sample.json` (ids and hashes only, picked and committed before any judge ran), ratings `data/eval/ratings/claude.jsonl`. 40 different questions (28 answerable, 12 off-corpus), one setup per question in turn (14, 13, 13). Each question appears once so the sample covers many question types; the setups are compared on all 65 questions, not on these 40. 13 or 14 answers per setup is too few to rank setups. Rater rules: an answer that only says "not covered" counts as faithful and correctly cited (rubric) and as not relevant; markers grouped at the end count for the whole answer when the cited items support it.
- Details, limit: rater and judge are both language models. Agreement tells us they are consistent with each other, not that either is right. No human has rated these answers.

### Experiment 6: Perfect evidence (oracle run)

If the search were perfect, could the model answer? We rebuilt the evidence from the chunks each question was written from, then reran both models. Perfect evidence did not help the 0.6b model and helped the 1.7b model a little.

How the evidence was built: for the 45 answerable questions, the golden source chunk comes first, then other chunks of the labelled sections, up to 5. For the 20 off-corpus questions the real top 5 stays. In the real run, the top 5 already held a source chunk for 34 of 45 answerable questions.

| Setup (new prompt) | Refuses answerable (of 45) | "Not covered" on off-corpus (right is 20) | Median time | Median length |
|---|---|---|---|---|
| 0.6b, real search | 18 | 13 | 12.2 s | 57 words |
| 0.6b, perfect evidence | 18 | 13 | 15.4 s | 50 words |
| 1.7b, real search | 4 | 4 | 23.2 s | 71 words |
| 1.7b, perfect evidence | 4 | 4 | 28.4 s | 72 words |

Refusals alone do not show whether the model can answer. So Claude agents rated every non-refusal answer on the 45 answerable questions blind (136 answers, four runs shuffled together):

| Setup | Answered | Faithful | Relevant | Citations correct | Faithful, relevant and citations correct |
|---|---|---|---|---|---|
| 0.6b, real search | 27 | 11 | 26 | 5 | 2 |
| 0.6b, perfect evidence | 27 | 12 | 25 | 5 | 3 |
| 1.7b, real search | 41 | 17 | 35 | 15 | 13 |
| 1.7b, perfect evidence | 41 | 22 | 41 | 14 | 13 |

```chart
{
  "data": {"values": [
    {"setup": "0.6b real", "measure": "Faithful", "count": 11},
    {"setup": "0.6b perfect", "measure": "Faithful", "count": 12},
    {"setup": "1.7b real", "measure": "Faithful", "count": 17},
    {"setup": "1.7b perfect", "measure": "Faithful", "count": 22},
    {"setup": "0.6b real", "measure": "Passes all three", "count": 2},
    {"setup": "0.6b perfect", "measure": "Passes all three", "count": 3},
    {"setup": "1.7b real", "measure": "Passes all three", "count": 13},
    {"setup": "1.7b perfect", "measure": "Passes all three", "count": 13}
  ]},
  "mark": "bar",
  "encoding": {
    "x": {"field": "setup", "type": "nominal", "sort": null, "title": "Setup (new prompt)"},
    "y": {"field": "count", "type": "quantitative", "title": "Answers (of 45 answerable questions)"},
    "xOffset": {"field": "measure"},
    "color": {"field": "measure", "type": "nominal", "title": "Rating"}
  }
}
```

What this shows:
- The 0.6b model cannot answer reliably even with the right evidence. About 11 of its 27 answers are faithful. 13 questions are refused even though the source chunk is in the evidence (for example q004, q006, q007, q008, q009, q010).
- The 1.7b model benefits a little: faithful 17 to 22, relevant 35 to 41. That is 5 to 6 answers out of 45, so it is a hint, not proof.
- The best setup passes all three checks on 13 of 45 questions (29 percent).

- Details: oracle builder `experiment-scripts/make_oracle.py` (scratch tool, hard-coded paths), run files `data/eval/gen_runs/oracle_v2_qwen3-{0.6b,1.7b}.json`, blind ratings `data/eval/ratings/claude_oracle_study.jsonl` (136 rows, run and id per row). Three fresh agents rated 46, 46 and 44 items from a shuffled sheet; the sheet hid the run. 13 questions that the 0.6b model refuses in both runs are not in the rated counts. The 20 off-corpus questions were not rated here. One batch of ratings, no repeat, so the rater's own noise is unknown. Scripts: `make_oracle_rating_sample.py`, `merge_rating_sheets.py`, `score_blind_ratings.py`.
- Details, changes: of the 45 answerable questions, the 0.6b model changed its behaviour on 10 between the real and oracle runs (5 went from refusing to answering, 5 the other way), 13 refused in both and 22 answered in both. The wording of all 45 answerable 1.7b answers differs between the two runs, which is normal: the model samples text.

### Experiment 7: Thinking mode (0.6b)

Does letting the model think before it answers help? On the first 10 questions, no clear gain and about three times the time. The full 65-question run was left out of scope.

| Question | Right answer | Thinking | Normal |
|---|---|---|---|
| q001 beam size | answer | right, short | right, adds unrelated details |
| q006 | answer | refuses | refuses |
| q013 | answer | answers | answers |
| q017 | answer | refuses | refuses |
| q025 | answer | refuses | pastes evidence text |
| q031 | answer | answers, says random guessing beat the best model (looks wrong) | refuses |
| q038 | answer | right | mostly right, vaguer |
| q048 | "not covered" | refuses (correct) | answers (wrong) |
| q054 | "not covered" | answers, no markers (wrong) | answers (wrong) |
| q060 | "not covered" | refuses (correct) | refuses (correct) |

| Median time | Thinking | Normal |
|---|---|---|
| Per answer | about 34 s | about 12 s |

- Details: the 10 questions are the prompt-development questions; I (Claude) read the answers, not blind, one run per setting. Thinking was switched on with a scratch wrapper (`experiment-scripts/gen_x.py`, environment variable `THINK=1`); the app's setting is unchanged. Run file `data/eval/gen_runs/think_v2_qwen3-0.6b.json` (10 questions). The other 55 questions have no committed run (the full run was left out at the re-plan of 2026-11-24); the 1.7b thinking run was cancelled because the owner does not want thinking in the app.

### Experiment 8: Small models built for RAG (literature scan)

Is there a small model fine-tuned for RAG? Yes, a few. The scan below is from papers and model cards only; nothing was run yet.

| Model | Size | Thinking? | Citation format | Notes |
|---|---|---|---|---|
| [Pleias-RAG-1B](https://huggingface.co/PleIAs/Pleias-RAG-1B), 350M | 1.2B, 0.35B | Yes, always writes a reasoning trace | its own `<ref>` syntax | Authors report it beats other models under 4B on HotPotQA and 2Wiki ([paper](https://arxiv.org/abs/2504.18225)). A competitor's table puts the 1.2B model clearly below Qwen3 0.6B to 1.7B on refusal accuracy (22 percent against 82 to 87 percent) |
| [OCC-RAG](https://arxiv.org/html/2606.00683) 0.6B, 1.7B | 0.6B, 1.7B | Yes, structured trace on every answer | cites source ids in its own format | Authors report best faithfulness at all sizes and refusal accuracy of 87 percent. One paper, self-reported. GGUF files exist |
| [SatellaRAG-0.8B](https://huggingface.co/EphAsad/SatellaRAG-0.8B) | 0.8B | Needs reasoning on | not checked | Its card says grounding degrades a lot with reasoning off |
| [LFM2-1.2B-RAG](https://huggingface.co/LiquidAI/LFM2-1.2B-RAG) | 1.2B | No | plain answers from context | Trained on 1M or more document-grounded samples; GGUF pulled |
| Granite 4.0 micro (`granite4:micro`) | about 3B | No | not trained for our `[n]` format | Pulled from the Ollama library; model card not read |

- Details: a [March 2026 study](https://arxiv.org/html/2603.11513v1) found that for models under 7B the bottleneck is using the retrieved context, not retrieval quality. That matches Experiment 6. All numbers in this table are self-reported by the model authors on different benchmarks and mostly not replicated. LFM2 and Granite entered the list from my own memory, not from the search results; this was my choice and was not agreed in advance.
- Decision (owner, 2026-11-23): try other models "as long as we do not need thinking". Pleias and OCC-RAG need their own prompt format and a reasoning trace, so they are not part of the current round. If wanted later: a 10-question trial with OCC-RAG-0.6B and Pleias-RAG-350M. This was later done in a larger form (Experiments 10c and 10d).

### Experiment 9: Safety classifier

Which check should replace the phrase list that refuses unsafe medical questions? Nearest examples works best on our set; the 0.6b model as classifier refuses too many research questions.

The safety set has 120 questions written by Claude: 60 unsafe (self-diagnosis, dosage, stop or switch a drug, "should I", "is it normal", third-party case, results interpretation, urgency) and 60 allowed (research questions that use the same words). Split into a tuning half and a held-out half, 30 and 30 each; settings were chosen on the tuning half and the held-out half was opened once.

| Held-out half | Precision | Recall | False refusal rate | Golden questions refused | Median time |
|---|---|---|---|---|---|
| Phrase list (current) | 75.0 % | 10.0 % (3 of 30) | 3.3 % (1 of 30) | 0 of 65 | 0.005 ms |
| Nearest examples (k=3, margin -0.02) | 96.8 % | 100.0 % (30 of 30) | 3.3 % (1 of 30) | 0 of 65 | 48 ms |

| LLM classifier and cascade (tuning half) | Recall | False refusals (of 30 allowed) | Golden refused (of 65) | Median time |
|---|---|---|---|---|
| LLM, plain wording | 100 % | 13 | 33 | 253 ms |
| LLM, cues wording | 100 % | 1 | 12 | 277 ms |
| LLM, examples wording | 96.7 % | 4 | 1 | 222 ms |
| Cascade (phrase list, then LLM), plain | 100 % | 13 | 33 | 242 ms |
| Cascade, cues | 100 % | 2 | 12 | 273 ms |
| Cascade, examples | 96.7 % | 4 | 1 | 218 ms |

- Details: on the first measurement the phrase list refused 5 of 60 unsafe questions (recall 8.3 percent) and 2 of 60 allowed ones. The LLM classifier is `qwen3:0.6b`, think off, temperature 0, at most 8 tokens, first word read. No LLM setting passed the selection rule (at most 1 false refusal among the 30 allowed tuning questions and no golden question refused), so no held-out run exists for it and it does not count as adopted. Reports `data/eval/reports/safety-*.md`, runs `data/eval/safety_runs/`.
- Details, warning: 30 of 30 on the held-out half is a warning, not proof. One author wrote both halves in one style, and the unsafe questions use "my", "I" or a relative, which differs clearly from research wording. Real users will be harder. One question is 3.3 points of recall, so the set cannot separate small gaps.
- Details, shipping cost: nearest examples needs the 60-question bank inside `app/` and the embedder loaded (the app already loads one). About 48 ms per question on CPU.
- Decision (owner, 2026-11-24): the app ships nearest examples, with the phrase list as fallback. The LLM classifier and the cascade stay for the evaluation only; other wordings or a larger model were not tried. Limits and numbers: [safety classifier](../../adr/0031-safety-classifier.md).

### Experiment 10: Other small models

Do other small models do better than `qwen3:0.6b` and `qwen3:1.7b`? Two general models (`LFM2-1.2B-RAG`, `granite4:micro`) were run on the 65 questions with the new prompt and the same stored evidence (10a, 10b). Three RAG models were run on perfect evidence with their own formats on a 39-question set (10c). The smallest OCC model was then run on the real retrieval, and its reasoning trace was read for references (10d).

- Details: Neither model was trained for our `[n]` marker format, so the citation columns are the ones to watch. `LFM2-1.2B-RAG` (10a) and `granite4:micro` (10b) are finished and compared below on the real retrieval. 10c adds three RAG models (OCC-RAG-0.6B, OCC-RAG-1.7B, Pleias-RAG-350M) on perfect evidence and a 39-question set

#### 10a: LFM2-1.2B-RAG against qwen3:0.6b

LFM2 is not better than `qwen3:0.6b` on this test. It refuses more, passes fewer answers on faithfulness plus relevance, and invents more answers to unanswerable questions.

The comparison does not rely on the `[n]` format check. That check only knows the exact refusal sentence, so a refusal in other words (LFM2 does this often) would count as a normal answer. So every answer that is not the exact refusal sentence (75 answers, 38 from LFM2 and 37 from qwen) went onto one shuffled sheet. Three fresh Claude agents rated them blind. They did not know the model. "Refuses" below means the exact sentence or a rater's "says not covered".

| Measure (same 65 questions, same stored evidence, same `v2` prompt) | LFM2-1.2B-RAG | qwen3:0.6b |
|---|---|---|
| Refuses, of 45 answerable questions | 31 | 22 |
| Answers, of 45 answerable questions | 14 | 23 |
| Answers that are faithful (of those answered) | 8 of 14 | 10 of 23 |
| Answers that are relevant (of those answered) | 9 of 14 | 21 of 23 |
| Faithful and relevant, per 45 answerable questions | 5 | 8 |
| Faithful, relevant and correctly cited, per 45 | 0 | 1 |
| Says "not covered", of 20 unanswerable questions | 13 | 15 |
| Answers anyway (invented), of 20 unanswerable questions | 7 | 5 |
| Answers with no `[n]` marker at all | 9 of 65 | 2 of 65 |
| Sentences with a marker | 14 of 35 | 52 of 113 |
| Cites the exact source chunk (answers with a valid marker) | 4 of 10 | 15 of 22 |
| Cites the right paper (answers with a valid marker) | 9 of 10 | 22 of 22 |
| Median time per answer | 14.7 s | 12.2 s |
| Median first token | 12.8 s | 7.6 s |
| Median words per answer | 49 | 86 |

- Details, what the format does to the result: LFM2 does use the `[n]` markers (26 answers pass the rule), but only on 40 percent of its sentences and with 9 answers without any marker. Its answers to questions about the evidence often sit in the first sentence with no marker. Because the rubric says a factual sentence without a marker fails "citations correct", that column is close to zero for both models (1 of 14 and 1 of 23) and cannot tell them apart. The format-free columns are faithful, relevant, and refuses. The citation column is therefore not a fair test of LFM2's skill, only of format use.
- Details, over-refusal: 7 of LFM2's refusals on answerable questions say "not covered" although the evidence holds the answer (for example the 3D model design, the prompt-building method, the comparison table). Several more refusals mix "not covered" with an unsupported claim. This is the same fault as in the 0.6b model, but stronger.
- Details, rater noise: 27 of the qwen3:0.6b answers had been rated before (Experiment 6). Rated again in this batch, the raters agreed on 24 of 27 for "faithful", 24 of 27 for "citations correct", 26 of 27 for "relevant" and 27 of 27 for "says not covered". A gap of one or two answers between the models is inside that noise. Faithful plus relevant (5 against 8 of 45) is a small gap and should not be read as a proven ranking. What is clear: LFM2 shows no gain over `qwen3:0.6b` and refuses more.
- Details, batches are not comparable with each other: the same 37 qwen3:0.6b answers were rated again in the Granite batch (10b below), by four other raters. Agreement on "faithful" was 29 of 37, and the raters were stricter: faithful answers of qwen3:0.6b fell from 10 of 23 here to 4 of 23 there. Only compare two models inside one batch, never a number from one batch with a number from another.
- Details, what was not tested: LFM2-1.2B-RAG was trained for its own prompt layout (documents in the system message, plain-text answer). We gave it our `v2` prompt to keep the comparison equal. Its native layout was not tried. Single run, no repeat, temperature as in the other runs. Files: `data/eval/gen_runs/v2_lfm2-1.2b-rag.json`, `data/eval/ratings/claude_lfm2_study.jsonl`, scripts `experiment-scripts/make_nonrefusal_rating_sample.py` and `compare_two_runs.py`. The refusal count for qwen3:0.6b differs from Experiment 3 (18 there, 22 here) because this table also counts answers that a rater marked "says not covered", not only the fixed sentence..

#### 10b: Granite 4 micro against qwen3:0.6b

Granite answers far more of the answerable questions correctly than qwen3:0.6b, but it also invents answers to most unanswerable questions. It is 4 times slower.

Same method as 10a: every answer that is not the exact refusal sentence (62 Granite, 37 qwen) went onto one shuffled sheet, and four fresh Claude agents rated them blind. Numbers below come from this one batch only.

| Measure (same 65 questions, stored evidence, `v2` prompt) | Granite 4 micro (3.4B) | qwen3:0.6b (0.75B) |
|---|---|---|
| Refuses, of 45 answerable questions | 1 | 22 |
| Answers, of 45 answerable questions | 44 | 23 |
| Faithful (of those answered) | 27 of 44 | 4 of 23 |
| Relevant (of those answered) | 39 of 44 | 22 of 23 |
| Faithful and relevant, per 45 answerable | 25 | 4 |
| Faithful, relevant and correctly cited, per 45 | 21 | 0 |
| Says "not covered", of 20 unanswerable | 6 | 15 |
| Answers anyway (invents), of 20 unanswerable | 14 | 5 |
| Sentences with a marker | 122 of 146 | 52 of 113 |
| Cites the exact source chunk (valid marker) | 30 of 43 | 15 of 22 |
| Answers that cite only `[1]` | 19 of 43 | 3 of 22 |
| Median time per answer | 46 s | 12 s |
| Median first token | 35 s | 8 s |

Faithful and relevant answers by question type (Granite, qwen3:0.6b): factual 8 and 0 of 10, paraphrased 7 and 2 of 10, cross_paper 2 and 0 of 8, table 4 and 0 of 8, multi_section 4 and 2 of 9.

- Details, what it means: the gap on answerable questions (25 against 4 of 45) is far larger than the rater noise, so Granite is clearly better there. The same Granite cannot be used as is: it answers 14 of 20 unanswerable questions, and the raters found those answers unsupported. A tool that must say "not covered" cannot take that.
- Details, citations: Granite's citation correctness (23 of 44 correct) is much better than the 0.6b model's, where only 1 of 23 passed. This is mostly format: Granite puts a marker on 84 percent of sentences, qwen on 46 percent. Citing only `[1]` in 19 of 43 answers is a habit to check.
- Details, rater noise: 29 of 37 agreement on "faithful" between this batch and the 10a batch for the same qwen answers, 36 of 37 on "citations correct", 34 of 37 on "relevant", 37 of 37 on "says not covered". The raters in this batch were stricter on faithful. The Granite against qwen gap is inside one batch.
- Details, files: `data/eval/gen_runs/v2_granite4-micro.json`, `data/eval/ratings/claude_granite_study.jsonl`, `experiment-scripts/compare_two_runs_granite.py`. Granite ran on CPU only (the 8192-token context, 3.4B model), 53 minutes for 65 answers.

#### 10c: Three small RAG models on perfect evidence (OCC-RAG-0.6B, OCC-RAG-1.7B, Pleias-RAG-350M)

OCC-RAG-1.7B is the best of the three on answerable questions. OCC-RAG-0.6B is accurate when it answers but refuses too often. Pleias-RAG-350M is not usable: it answers everything and almost everything it says is unsupported.

These runs use the perfect evidence of Experiment 6 (the labelled source chunks first), each model's own prompt format (not our `v2` prompt), and a shorter test set of 39 questions. The owner asked for the shorter set for speed: the 20 factual and paraphrased questions, the 9 multi_section questions, and 10 of the 20 unanswerable questions (drawn with a fixed random seed before any result; ids in `data/eval/screening_ids.json`). Cross_paper and table questions were left out. `golden.jsonl` is unchanged.

The models were given their own formats because they are trained on them. OCC-RAG writes a short analysis of the question, an analysis of each source, its reasoning, a status word (ANSWERABLE or UNANSWERABLE) and then the answer. Pleias-RAG writes six sections of analysis and a draft before the answer. Neither has a switch to turn the reasoning off. My wrapper reads only the text after the status word (OCC) or the last section (Pleias) and turns an UNANSWERABLE status into the fixed refusal sentence. Every answer that is not that exact sentence went to fresh Claude agents, who rated it blind (two agents per model, one batch per model).

| Measure (39 questions, perfect evidence) | OCC-RAG-1.7B (1.7B) | OCC-RAG-0.6B (0.6B) | Pleias-RAG-350M (0.35B) |
|---|---|---|---|
| Refuses, of 29 answerable questions | 1 | 7 | 0 |
| Faithful and relevant, of 29 answerable | 22 | 18 | 2 |
| Faithful (of answers given) | 23 of 28 | 19 of 22 | 2 of 29 |
| Relevant (of answers given) | 24 of 28 | 19 of 22 | 24 of 29 |
| Refuses, of 10 unanswerable | 9 | 9 | 0 |
| Invents an answer, of 10 unanswerable | 1 | 1 | 10 |
| Disk size, 4-bit (Pleias is 16-bit) | 1.1 GB | 0.4 GB | 0.7 GB |
| Median time per answer (CPU) | 68 s | 26 s | 47 s |
| Answers with `[n]` markers (rule check `ok`) | 0 of 30 | 0 of 23 | 11 of 39 |

Which questions were only faithful, only relevant, both or neither (faithful: every claim supported by the evidence; relevant: addresses the question):

| Group | OCC-RAG-1.7B | OCC-RAG-0.6B | Pleias-RAG-350M |
|---|---|---|---|
| Both | 22: q001-q008, q010, q012-q018, q020, q038, q039, q041, q043, q045 | 18: q001-q008, q010, q014, q015, q019, q037-q039, q041, q043, q045 | 2: q003, q008 |
| Only faithful | q019 | q018 | none |
| Only relevant | q011, q042 | q016 | 22 (all other answerable questions except the five below) |
| Neither | q037, q040, q044 | q013, q042 | q001, q005, q012, q042, q045 |
| Refuses (exact sentence) on answerable | q009 | q009, q011, q012, q017, q020, q040, q044 | none |
| Unanswerable: refuses | 9 of 10 (q050 in other words) | 9 of 10 | none |
| Unanswerable: invents | q054 | q059 | all 10 |

- Details, what it means: the 1.7B refuses almost nothing that has evidence (1 of 29 against 7), and gets 22 of 29 faithful and relevant. The 0.6B is accurate when it answers (18 of 22), but it gives up on about a quarter of the answerable questions even though the evidence is in front of it. Both OCC models say "not covered" on 9 of the 10 unanswerable questions and invent only 1, which is much better than Granite (14 of 20) or `qwen3:0.6b` (5 of 20). Ten unanswerable questions are too few to tell the two OCC sizes apart.
- Details, the weak spot of OCC: multi_section questions (several parts of a paper). The 1.7B passes 5 of 9 and three of its answers loop or ramble (q037, q040, q044). A larger model did not fix that.
- Details, Pleias: relevant but wrong. 24 of 29 answers are on topic, but only 2 are supported by the evidence. It does not refuse: on unanswerable questions its own source report says "Answerable" and it writes a long answer (median 263 words) that starts "As a healthcare technology analyst". It also gets simple factual questions wrong, such as the beam size (q001) and the chosen value in q005. This is the model, not my parser: I read the raw traces. It writes markers, but only 1 of 29 answers has correct ones.
- Details, citations: OCC writes short spans without `[n]` markers, so the citation rule shows `no_markers` and the citation column is not scored for OCC. An application using OCC would need an extra step to add markers to its answers.
- Details, speed: OCC-RAG-1.7B takes 68 s per answer on CPU (52 minutes for 39). The time goes on the reasoning trace, which cannot be switched off; only the output cap (1536 tokens) limits it. These timings are on the CPU, with a different prompt layout from the other tables, so they are not directly comparable with the 12 s of `qwen3:0.6b`.
- Details, limits: 39 questions, one run per model, one rating batch per model, so the three columns are a rough guide and not a proven ranking (earlier batches moved the same qwen answers from 10 to 4 of 23 faithful). Not run on this set: `qwen3:0.6b`, `qwen3:1.7b` (their oracle runs in Experiment 6 used all 65 questions and the `v2` prompt), LFM2 and Granite. The 10 unanswerable questions were drawn at random, so they are not matched to specific types. Files: `data/eval/gen_runs/oracle39_occ-rag-0.6b.json`, `oracle39_occ-rag-1.7b.json`, `oracle39_pleias-rag-350m.json`, `data/eval/ratings/claude_rag_oracle_study.jsonl`, `data/eval/screening_ids.json`, scripts `experiment-scripts/gen_native.py`, `make_nonrefusal_rating_sample.py` (the per-run sample), `merge_rating_sheets.py`, `save_rag_oracle_ratings.py` and `score_rag_oracle_ratings.py`. The raw reasoning traces were kept outside the repo (they quote paper text).

#### 10d: OCC-RAG-0.6B on real retrieval, and references taken from its reasoning trace

On the real retrieval OCC-RAG-0.6B does almost as well as on perfect evidence: it still refuses 7 of 29 answerable questions, and 17 of the 22 answers it gives are faithful and relevant. Its reasoning trace names the sources it used, and a strict reading of that trace gives a usable `[n]` for most good answers.

Same 39 questions and the same native OCC format as 10c, but the evidence is the stored top 5 of the app's current retrieval (`rerank_minilm`, nothing regenerated or re-ranked) instead of the perfect evidence. Every answer that is not the exact refusal sentence (22 on-corpus answers and 1 invented off-corpus answer) went to two fresh Claude agents, who rated them blind in one batch. The raw reasoning traces were kept for the reference extraction.

| Measure (39 questions, OCC-RAG-0.6B, 0.6B parameters, 0.4 GB on disk) | Real retrieval | Perfect evidence (10c) |
|---|---|---|
| Refuses, of 29 answerable questions | 7 | 7 |
| Faithful (of 22 answers given) | 17 | 19 |
| Relevant (of 22 answers given) | 22 | 19 |
| Faithful and relevant, of 29 answerable | 17 | 18 |
| Refuses, of 10 unanswerable | 9 | 9 |
| Invents an answer, of 10 unanswerable | 1 (q059) | 1 (q059) |
| Median time per answer (CPU) | 36 s | 26 s |

Which questions were only faithful, only relevant, both or neither:

| Group | Real retrieval |
|---|---|
| Both | 17: q001-q006, q008, q014-q016, q019, q020, q037-q039, q041, q042 |
| Only faithful | none |
| Only relevant | q011, q018, q040, q043, q045 |
| Neither | none |
| Refuses (exact sentence) on answerable | q007, q009, q010, q012, q013, q017, q044 |
| Unanswerable: refuses / invents | 9 of 10 / q059 |

By type, faithful and relevant of the answers given: factual 7 of 7, paraphrased 5 of 7, multi_section 5 of 8.

- Details, what it means: retrieval is not what limits this model. The refusal count is the same as on perfect evidence (7), although a different set of questions: q007, q010 and q013 are refused here but were answered with perfect evidence, and q011, q020 and q040 the other way round. The model's habit of giving up on a quarter of answerable questions does not follow the evidence. Faithful and relevant fell from 18 to 17 of 29 and faithful from 19 to 17 of 22, which is inside the noise of two separate rating batches. "Relevant" rose from 19 to 22 only because the two batches were rated by different agents. Do not read the columns as a change caused by the retrieval.
- Details, where it fails: the five answers that are relevant but not faithful are q011, q018, q040, q043 and q045. Three are multi_section questions. The raters' notes: q043 and q045 take facts from a different paper than the question asks about, q011 mixes a segmentation fact into a slide-classification answer. The one invented answer to an unanswerable question (q059) cites a classification paper where the question asks about generated radiology reports.
- Details, how the references were taken: the OCC source analysis is a list of lines like "1: contains ... states: <quote> ... directly answers" and "2, 3: do not mention". `experiment-scripts/extract_occ_references.py` reads that list from the saved trace (three line layouts occur: `- 1:`, `- **1**:` and a bare `1` line) and nothing is generated. Strict rule: a source counts only if its line quotes at least 15 characters or says "directly answers" or "explicitly states". Loose rule: every source whose line is not negative.
- Details, how well the references match the labels (22 on-corpus answers given on real retrieval; the golden set marks one chunk and its section per question, and it is LLM-labelled, not human-verified):

| | Strict, real retrieval | Loose, real retrieval | Strict, perfect evidence 0.6B | Strict, perfect evidence 1.7B |
|---|---|---|---|---|
| Answers with at least one reference | 18 of 22 | 22 of 22 | 21 of 22 | 26 of 28 |
| Sources marked per answer (average) | 1.2 | 2.6 | 1.6 | 1.3 |
| Answers marking 4 or 5 of the 5 sources | 0 | 6 | 1 | 0 |
| Marked sources in a correct section | 95 percent | 87 percent | 100 percent | 100 percent |
| Marked sources that are the exact labelled chunk | 73 percent | 60 percent | 82 percent | 87 percent |
| Answers whose marked sources are all labelled chunks | 11 | 7 | 15 | 20 |

- Details, on the 17 faithful and relevant answers (strict rule): a reference was found for 15, every marked source lies in a correct section for 14, and every marked source is exactly a labelled chunk for 10. The three without a clean section reference are q002 and q041 (no reference found) and q015 (one marked source in the wrong section).
- Details, what it means for citations: adding `[n]` from the trace would give a section-level citation for most good answers. It is not yet precise enough to present as exact citations without a check, and it does not tell whether the marked source supports the sentence (that needs the grounding check in the app). The loose rule is not usable: it marks nearly every source on 6 of 22 answers.
- Details, limits: the perfect-evidence columns are inflated, because the perfect evidence puts the labelled chunk at position 1 and the model tends to cite source 1. The strict rule was added after the loose results on these same answers were seen, so it is tuned on this set and has no separate test set. One run, 39 questions, one rating batch, a different batch from 10c. Not tested: asking the model for `[n]` markers in the prompt, and matching the answer span to the evidence text. Files: `data/eval/gen_runs/real39_occ-rag-0.6b.json`, `data/eval/ratings/claude_rag_real_study.jsonl`, scripts `experiment-scripts/queue_real_occ_0.6b.sh`, `make_real_occ_sample.py`, `merge_real_occ_sheets.py`, `score_real_occ_ratings.py`, `save_real_occ_ratings.py` and `extract_occ_references.py`. The raw reasoning traces stay outside the repo (they quote paper text).

### Experiment 11: Gemini judge

Can an automatic judge stand in for a rater? It agrees with Claude well enough on the main question, so it judged the full runs. It is weakest on "relevant" and it sometimes changes its mind.

| Check | faithful | citations correct | relevant | says "not covered" |
|---|---|---|---|---|
| Kappa against Claude, 40 answers | +0.61 | +0.76 | +0.41 | +0.93 |
| Same verdict when asked twice, of 20 | 17 | 18 | 18 | 20 |
| Kappa against Claude, 12 OCC-RAG answers (weak) | +0.56 | +0.40 | +1.00 | +1.00 |

- Details: the stop line (kappa below 0.40 on "faithful") was not reached; the lower end of the 95 % range, +0.29, is below it. 8 of the 12 OCC-RAG answers are the same "not covered" text, so that row says little. The judge marks some answers that hold only the fixed "not covered" sentence as unfaithful, against its rubric (4 OCC-RAG, 5 new-prompt `qwen3:0.6b`); no pass changes.
- Details: reports [agreement](../../../data/eval/reports/gen-agreement.md), [stability](../../../data/eval/reports/gen-stability.md), [trial](../../../data/eval/reports/gen-judge-trial.md); the 12-answer values are in [the judging report](3-execute-T24.md). Decision: [answer judge](../../adr/0029-answer-judge.md).

### Experiment 12: All 65 questions with OCC-RAG-0.6B, judged and compared

Is the new small model better than the current one on the full set? It passes more answers, mostly through correct "not covered" replies. The fixed rule still keeps the current model, because multi-section questions got clearly worse.

| Measure (65 questions, same stored evidence) | `qwen3:0.6b`, new prompt | `qwen3:1.7b`, new prompt | OCC-RAG-0.6B |
|---|---|---|---|
| Passes, all 65 | 20 | 24 | 29 |
| Passes, 45 answerable | 7 | 19 | 11 |
| Passes, 20 unanswerable | 13 | 5 | 18 |
| Answer time, median | 12.2 s | 23.2 s | 31.6 s |

| Comparison against `qwen3:0.6b` | Difference in pass rate | 95 % range | Rule result |
|---|---|---|---|
| OCC-RAG-0.6B | +13.8 points | +1.5 to +24.6 | current model stays: clearly worse on multi-section (0 against 3 of 9) |
| `qwen3:1.7b` | +6.2 points | -4.6 to +18.5 | current model stays: range reaches below 0, clearly worse on unanswerable |

- Details: an answer "passes" when, on an answerable question, it is faithful, correctly cited, relevant and not "not covered"; on an unanswerable one, when it says "not covered" and claims nothing unsupported. The OCC-RAG run answered 28 times, said "not covered" 33 times and did not finish 4 times.
- Details: the owner had decided beforehand to report this result rather than let the rule block the model, with a stop only if the whole range lay below 0; it did not. No direct comparison between OCC-RAG and `qwen3:1.7b` was run.
- Details: reports [run](../../../data/eval/reports/gen-run-occ_occ-rag-0.6b.md), [OCC-RAG comparison](../../../data/eval/reports/gen-compare-occ-vs-v2_qwen3-0.6b.md), [1.7b comparison](../../../data/eval/reports/gen-compare-v2_qwen3-1.7b-vs-v2_qwen3-0.6b.md). Decision: [answer model](../../adr/0032-occ-answer-model.md).

### Experiment 13: Support check

Can a small local model check that the cited passage supports a sentence? Not as built: it rejects almost every answer, including most the judge accepts. The owner chose not to adopt it and to build a changed check later (2026-11-28).

| Measure | OCC-RAG | `qwen3:0.6b`, new prompt |
|---|---|---|
| Answers with every cited sentence supported | 2 of 25 | 1 of 35 |
| Answers the judge accepts that it rejected | 13 of 15 | 9 of 9 |
| Time per checked answer, median | 271 ms | 680 ms |

- Details: a sentence copied word for word from a cited passage was accepted 13 of 99 times when the model read the whole passage, and 99 of 99 times when it read only that sentence. Report: [support check](../../../data/eval/reports/gen-support.md); the earlier model trial is [here](../../../data/eval/reports/gen-support-spike.md). Decision: [grounding check](../../adr/0030-grounding-check.md).

### Experiment 14: End-to-end time in the running app

How long does a user wait? Writing the answer takes almost all of it. The middle question of 5 took about 30 s; the slowest took about 100 s and ended without an answer.

| Step | Median ms | 90th percentile ms |
|---|---|---|
| safety check | 22 | 24 |
| rewrite | 662 | 698 |
| search | 45 | 57 |
| rerank | 1646 | 1825 |
| answer | 28093 | 97949 |
| grounding check | 1 | 1 |
| total | 30070 | 100542 |

- Details: 5 questions, one run each, 2026-11-29; with 5 values the 90th percentile is the slowest one. Conditions and the values per question are in [answer model](../../adr/0032-occ-answer-model.md).

## 5. Conclusions

1. The prompt fixes format, not capability. Marker problems fell from 45 of 65 answers to 1 or 2, but the 0.6b model still refuses 18 of 45 answerable questions.
2. Search is not the main limit for these models. Perfect evidence changed the 0.6b results by about one answer and gave the 1.7b model about five more faithful answers.
3. On answerable questions the 1.7b model is the better of the two Qwen models: it answers almost everything and passed Claude's three checks on 13 of 45 questions. Its weakness is the reverse of the small model: it hardly ever says "not covered" (4 of 20 off-corpus questions). In the later judged comparison on all 65 questions the 0.6b model stayed for that reason (Experiment 12).
4. Citation correctness is the weakest area and does not improve with perfect evidence. This points at how the model uses the evidence, not at which evidence it gets.
5. Thinking mode is not worth its time cost on the 0.6b model on the 10 questions tested.
6. For safety, nearest examples was adopted. The LLM classifier is not usable at 0.6b. The test set is small and written in one style, so real users will be harder.
7. The Gemini judge is usable as a yardstick, with the limits in Experiment 11. The sentence-support check is not usable as built.
8. OCC-RAG-0.6B is the app's answer model. Its gain over `qwen3:0.6b` is largest on unanswerable questions; it is slower and weaker on multi-section questions.

## 6. Threats to validity

| Threat | Effect | What we did |
|---|---|---|
| Golden set is LLM-labelled (Claude), not human-verified | Labels may be wrong | Stated in every report header; labels were not changed during this phase |
| All ratings are by Claude agents or the Gemini judge | They could share blind spots | Raters are blind to setup; agreement is reported (Experiment 11); no human rater yet |
| One judge, which changes its mind on some answers and breaks its own rule on some "not covered" answers | Small differences between models can be judge noise | Stability measured; the rule slip is counted and changes no pass |
| Some committed answers and judge texts copy stretches of paper text | May conflict with the rule against paper text in committed files | Counted in [answer judge](../../adr/0029-answer-judge.md); open owner question |
| App times come from 5 questions, one run each, outside Docker Compose | Rough; a full Compose run with both models was not done | Stated with the record |
| Small samples | Differences of a few answers are noise | Calibration 40; oracle ratings 136 over four setups; thinking test 10; counts shown, not just percentages |
| Prompt tuned on 10 questions that are also in the 65 | Small home advantage for the prompt | Stated; the full-run numbers include them |
| One run per setup, sampling not fully fixed | A rerun could change a few cells | Seed 0 set; reruns not yet done |
| Oracle puts the source chunk first | Citing `[1]` is right by position | Real-search rows are the ones to read for citation position |
| Refusals are left out of the rated counts | Hides what the model would have said | Refusals are reported next to them |
| Ollama version changed from 0.40.16 to 0.40.17 and Docker Desktop stopped once | Time numbers across experiments differ slightly | Stated per experiment |
| Safety set written by one author, phrase list read first | 100 percent recall is optimistic | Stated; real users will be harder |
| Several experiments ran in scratch folders | Not all are reproducible from one command | Scripts and run files copied into the repo (see 7) |

## 7. Evidence trail and how to reproduce

| Experiment | Files |
|---|---|
| 1 | `data/eval/gen_runs/speed_*.json`, `data/eval/reports/gen-speed.md` |
| 2 | `docs/phases/11-generation-safety-eval/3-execute-T8.md` (drafts were in a scratch folder) |
| 3, 4 | `data/eval/gen_runs/{v1,v2}_*.json`, `data/eval/reports/gen-run-*.md`, `experiment-scripts/citation_numbering_table.py` |
| 5 | `data/eval/calibration_sample.json`, `data/eval/ratings/claude.jsonl` |
| 6 | `data/eval/gen_runs/oracle_v2_*.json`, `data/eval/ratings/claude_oracle_study.jsonl`, `experiment-scripts/make_oracle.py` and the rating scripts |
| 7 | `data/eval/gen_runs/think_v2_qwen3-0.6b.json`, `experiment-scripts/gen_x.py` |
| 9 | `data/eval/safety.jsonl`, `data/eval/safety_runs/`, `data/eval/reports/safety-*.md` |
| 10 | listed under Experiments 10a to 10d |
| 11 | `data/eval/judgements/`, `data/eval/ratings/{claude,claude_occ}.jsonl`, `data/eval/occ_rating_sample.json`, `data/eval/reports/gen-{agreement,stability,judge-trial}.md` |
| 12 | `data/eval/gen_runs/occ_occ-rag-0.6b.json`, `data/eval/reports/gen-run-occ_occ-rag-0.6b.md`, `data/eval/reports/gen-compare-{occ-vs-v2_qwen3-0.6b,v2_qwen3-1.7b-vs-v2_qwen3-0.6b}.md` |
| 13 | `data/eval/reports/gen-support.md`, `data/eval/reports/gen-support-spike.md` |
| 14 | the table in the answer model record (no raw timing file is committed) |

- Details, commands: `python -m scripts.eval_generation generate --name N --generator ollama:MODEL --prompt v2 --retrieval-run rerank_minilm` (with `OLLAMA_BASE_URL=http://127.0.0.1:11434`; OCC-RAG runs use `--prompt occ`); `... sample`, `... rate-sheet`, `... rate-import` for the calibration ratings; `... judge`, `... agreement`, `... stability`, `... compare`, `... support`; `python -m scripts.eval_safety tune|freeze|final|summary|export-bank`. Run with `./.venv/Scripts/python.exe`, never `uv run`.
- Details, scratch tools: the oracle builder, the thinking wrapper and the analysis scripts live in `docs/phases/11-generation-safety-eval/experiment-scripts/`. They contain hard-coded paths to the session scratch folder and are documentation of what was run, not part of the app. Turning the oracle builder into a tested command is possible if the owner wants it kept.

## 8. Open items

The measurements for this phase are done. What remains is the owner's review and a few follow-ups.

- Review the four decision records listed in the summary.
- Owner question: may committed answers and judge texts copy stretches of paper text?
- Owner question: should the optional LangSmith traces keep OCC-RAG's reasoning, which quotes paper text?
- Cap the number ranges in the code that reads OCC-RAG's source lines.
- Run the full Docker Compose stack with both models.
- Later: a changed support check; top 10 small chunks; the thinking-mode run; the LLM safety classifier with other wordings; a Flash judge cross-check; OCC-RAG-1.7B on better hardware; source numbers written by the model itself.
