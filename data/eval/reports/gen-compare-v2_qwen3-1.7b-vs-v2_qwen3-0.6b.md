# Generation comparison: v2_qwen3-1.7b against v2_qwen3-0.6b

Note: the judge is an LLM (Gemini), checked only against Claude's ratings (also an LLM); there is no human rater. The golden set is LLM-labelled (Claude), not human-verified.

- A (baseline side): `v2_qwen3-0.6b`, generator `ollama:qwen3:0.6b`, prompt `v2` (`970b9137bc6b`), retrieval `rerank_minilm` top 5, git `02c52aa`, 65 answers
- B (candidate side): `v2_qwen3-1.7b`, generator `ollama:qwen3:1.7b`, prompt `v2` (`970b9137bc6b`), retrieval `rerank_minilm` top 5, git `02c52aa`, 65 answers
- Judge: `gemini-3.5-flash-lite`, config sha256 `63c235df2eb7` (same for both runs)
- Score: answer passes (1 or 0) on 65 questions; bootstrap 1000 resamples within each type, numpy default_rng(0), 95 % percentile range

## Decision

**A stays**: lower end of the range is -0.0462, not above 0; clearly worse on: off_corpus.

| Pass rate A | Pass rate B | Mean delta (B - A) | 95 % range | Wins / losses / ties |
|---|---|---|---|---|
| 0.308 | 0.369 | +0.062 | [-0.0462, +0.1846] | 13 / 9 / 43 |

Rule: B replaces A only if the lower end of the range is above 0 and no type is clearly worse (mean delta <= -0.05 and more losses than wins). A win is a question B passes and A does not.

Answer passes: on-corpus, the answer is faithful, its citations are correct, it is relevant, and it does not say "not covered". Off-corpus, it says "not covered" and claims nothing the evidence does not support.

## By question type

| Type | n | Pass rate A | Pass rate B | Mean delta | W / L / T | Clearly worse |
|---|---|---|---|---|---|---|
| factual | 10 | 0.000 | 0.500 | +0.500 | 5 / 0 / 5 | no |
| paraphrased | 10 | 0.300 | 0.400 | +0.100 | 1 / 0 / 9 | no |
| cross_paper | 8 | 0.000 | 0.250 | +0.250 | 2 / 0 / 6 | no |
| table | 8 | 0.125 | 0.375 | +0.250 | 2 / 0 / 6 | no |
| multi_section | 9 | 0.333 | 0.556 | +0.222 | 2 / 0 / 7 | no |
| off_corpus | 20 | 0.650 | 0.250 | -0.400 | 1 / 9 / 10 | yes |

## Rates

| Rate | A: v2_qwen3-0.6b | B: v2_qwen3-1.7b |
|---|---|---|
| Answer passes, all questions | 31 % | 37 % |
| Answer passes, on-corpus | 16 % | 42 % |
| Answer passes, off-corpus | 65 % | 25 % |
| Faithful, on-corpus | 36 % | 47 % |
| Citations correct, on-corpus | 33 % | 49 % |
| Relevant, on-corpus | 58 % | 93 % |
| Faithful, off-corpus | 65 % | 35 % |
| Says not covered, off-corpus (correct) | 75 % | 30 % |
| Says not covered, on-corpus (false) | 47 % | 11 % |
| Citation rule passed, all | 94 % | 97 % |
| Citation rule passed, on-corpus | 93 % | 98 % |
| Citation rule passed, off-corpus | 95 % | 95 % |
| Answer time ms, median / 90th percentile | 12192 / 17181 | 23156 / 28097 |
| Time to first token ms, median / 90th percentile | 7551 / 11238 | 15281 / 19115 |

On-corpus and off-corpus rows use only that group's questions. The answer times are the generator's own and depend on the machine.
