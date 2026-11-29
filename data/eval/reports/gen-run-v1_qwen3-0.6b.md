# Generation run `v1_qwen3-0.6b` (Phase 11, T9)

Note: the golden set is LLM-labelled (Claude), not human-verified. This report has no judge result yet; it only counts what the citation rule and the clock say.

## Setup

| Item | Value |
|---|---|
| Generator | `ollama:qwen3:0.6b` |
| Prompt | `v1` (sha256 `5e940cbed810`) |
| Evidence | stored hits of retrieval run `rerank_minilm`, top 5 |
| Questions | 65 (45 on-corpus, 20 off-corpus) |
| Server | Windows Ollama at 127.0.0.1:11434, nothing else heavy running (timing lock held) |

## Citation rule outcome

| Outcome | Answers |
|---|---|
| ok | 12 |
| not_covered | 0 |
| no_markers | 45 |
| bad_marker | 0 |
| uncited_paragraph | 8 |

Answers that contain the not-covered sentence: 0 of 45 on-corpus questions (should be few), 0 of 20 off-corpus questions (should be all).

By question type (outcome counts):

| Type | ok | not_covered | no_markers | bad_marker | uncited_paragraph |
|---|---|---|---|---|---|
| cross_paper | 5 | 0 | 3 | 0 | 0 |
| factual | 2 | 0 | 7 | 0 | 1 |
| multi_section | 0 | 0 | 8 | 0 | 1 |
| off_corpus | 2 | 0 | 13 | 0 | 5 |
| paraphrased | 1 | 0 | 8 | 0 | 1 |
| table | 2 | 0 | 6 | 0 | 0 |

## Time and length

| Measure | Median | 90th percentile |
|---|---|---|
| Total answer time (s) | 22.9 | 32.2 |
| Time to first token (s) | 10.3 | 13.1 |
| Answer length (words) | 158 | 236 |
