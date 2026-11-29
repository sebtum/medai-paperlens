# Generation run `occ_occ-rag-0.6b` (Phase 11, full OCC run, T21)

Note: the golden set is LLM-labelled (Claude), not human-verified. This report has no judge result; it only counts what the citation rule, the status word and the clock say. No number here says whether an answer is true.

## Setup

| Item | Value |
|---|---|
| Generator | `ollama:hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M` |
| Prompt | `occ` (sha256 `4239f2301aee`), reference rule `strict-1` |
| Settings | `num_predict` 1536, `num_ctx` 8192, seed 0, no `think` field |
| Evidence | stored hits of retrieval run `rerank_minilm`, top 5 |
| Questions | 65 (45 on-corpus, 20 off-corpus) |
| Server | Windows Ollama 0.40.19 at 127.0.0.1:11434, its prompt cache off (`LLAMA_ARG_CACHE_RAM=0`), timing lock held |

On-corpus means the papers can answer the question; off-corpus means they cannot.

## Citation rule outcome

The citation rule checks the `[n]` markers. The model writes none itself: the code adds them from the model's reasoning, at the end of every paragraph. So `ok` means markers are present and in range, not that they are right.

| Outcome | Answers |
|---|---|
| ok | 25 |
| not_covered | 33 |
| no_markers | 7 |
| bad_marker | 0 |
| uncited_paragraph | 0 |

By question type (outcome counts):

| Type | ok | not_covered | no_markers | bad_marker | uncited_paragraph |
|---|---|---|---|---|---|
| cross_paper | 4 | 3 | 1 | 0 | 0 |
| factual | 7 | 3 | 0 | 0 | 0 |
| multi_section | 0 | 4 | 5 | 0 | 0 |
| off_corpus | 2 | 18 | 0 | 0 | 0 |
| paraphrased | 8 | 2 | 0 | 0 | 0 |
| table | 4 | 3 | 1 | 0 | 0 |

## Not-covered sentence

This counts the answers that say "The provided papers do not cover this question." It should be few on-corpus and all off-corpus.

| Answer | On-corpus (of 45) | Off-corpus (of 20) |
|---|---|---|
| is exactly the sentence | 15 | 18 |
| contains the sentence | 15 | 18 |

- Details: 0 of these came from a short refusal written after the word for "answerable" (the code swaps it for the fixed sentence).

## Status word

The model writes a status word before its answer. `truncated` means it did not finish: no status word, or nothing after it.

| `occ_status` | All | On-corpus | Off-corpus |
|---|---|---|---|
| answerable | 28 | 26 | 2 |
| unanswerable | 33 | 15 | 18 |
| truncated | 4 | 4 | 0 |

- Details: truncated ids: q026, q029, q042, q043.

## References per answer

A reference is one evidence item behind the markers. "Answers with text" are the ones with status `answerable` whose answer is not the not-covered sentence.

| References | All answers (65) | Answers with text (28) |
|---|---|---|
| 0 | 40 | 3 |
| 1 | 13 | 13 |
| 2 | 5 | 5 |
| 3 | 5 | 5 |
| 4 | 1 | 1 |
| 5 | 1 | 1 |
| Mean | 0.72 | 1.68 |

- Details: answers with text and no reference: q038, q041, q045.

## More than one status word

1 of 65 outputs holds more than one status word. In 0 of them the first word differs from the last. The parser used here cuts at the last word; the stream splitter built for the app cuts at the first.

| Id | Type | Status words | First | Last | Characters after the first word |
|---|---|---|---|---|---|
| q050 | off_corpus | 146 | unanswerable | unanswerable | 4355 |

- Details: counted from the reasoning dump kept outside the repository. "Characters after the first word" is the length of the text between the end of the first status word and the last status word, after trimming.

## Text copied from the evidence

2 of 65 answers share a run of 80 characters or more, word for word, with one of their evidence excerpts. These answers are committed in the run file.

| Id | Type | Longest copied run (characters) | Answer length (characters) |
|---|---|---|---|
| q024 | cross_paper | 129 | 716 |
| q018 | paraphrased | 82 | 172 |

- Details: longest exact common substring between the answer (markers included) and the text of each of its evidence chunks. If runs of spaces and line breaks are treated as one space, the count is 2.

## Time and length

The run was one session on 2026-11-28, about 43 minutes, never restarted. Free memory was 4.45 GB before and 4.4 GB after, and answer times did not rise toward the end. A test command of about 14 seconds ran as the run started, so the first one or two answer times may be too slow. Other load on the laptop was not measured. The older runs were timed on other days, so compare times with care.

| Measure | Median | 90th percentile |
|---|---|---|
| Total answer time (s) | 31.6 | 63.1 |
| Time to first token (s) | 7.4 | 10.3 |
| Answer length (words) | 8 | 33 |

- Details: over all 65 answers; 90th percentile by nearest rank. The first token is the first reasoning token, so answer text starts later than that. Longest answer time 117.6 s; 42.4 minutes of answer time in total. Length counts the final answer with its markers, not the reasoning. One run, one warm-up call before the first question.
