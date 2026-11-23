# Generation run `v2_qwen3-0.6b` (Phase 11, T9)

Note: the golden set is LLM-labelled (Claude), not human-verified. This report has no judge result yet; it only counts what the citation rule and the clock say.

## Setup

| Item | Value |
|---|---|
| Generator | `ollama:qwen3:0.6b` |
| Prompt | `v2` (sha256 `970b9137bc6b`) |
| Evidence | stored hits of retrieval run `rerank_minilm`, top 5 |
| Questions | 65 (45 on-corpus, 20 off-corpus) |
| Server | Windows Ollama at 127.0.0.1:11434, nothing else heavy running (timing lock held) |

## Citation rule outcome

| Outcome | Answers |
|---|---|
| ok | 33 |
| not_covered | 28 |
| no_markers | 2 |
| bad_marker | 2 |
| uncited_paragraph | 0 |

Answers that contain the not-covered sentence: 18 of 45 on-corpus questions (should be few), 13 of 20 off-corpus questions (should be all).

By question type (outcome counts):

| Type | ok | not_covered | no_markers | bad_marker | uncited_paragraph |
|---|---|---|---|---|---|
| cross_paper | 5 | 3 | 0 | 0 | 0 |
| factual | 5 | 5 | 0 | 0 | 0 |
| multi_section | 8 | 1 | 0 | 0 | 0 |
| off_corpus | 7 | 12 | 1 | 0 | 0 |
| paraphrased | 6 | 2 | 0 | 2 | 0 |
| table | 2 | 5 | 1 | 0 | 0 |

## Time and length

| Measure | Median | 90th percentile |
|---|---|---|
| Total answer time (s) | 12.2 | 17.2 |
| Time to first token (s) | 7.6 | 11.3 |
| Answer length (words) | 57 | 110 |
