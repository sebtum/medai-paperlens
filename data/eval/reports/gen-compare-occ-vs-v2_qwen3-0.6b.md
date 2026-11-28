# Generation comparison: occ_occ-rag-0.6b against v2_qwen3-0.6b

Note: the judge is an LLM (Gemini), checked only against Claude's ratings (also an LLM); there is no human rater. The golden set is LLM-labelled (Claude), not human-verified.

- A (baseline side): `v2_qwen3-0.6b`, generator `ollama:qwen3:0.6b`, prompt `v2` (`970b9137bc6b`), retrieval `rerank_minilm` top 5, git `02c52aa`, 65 answers
- B (candidate side): `occ_occ-rag-0.6b`, generator `ollama:hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M`, prompt `occ` (`4239f2301aee`), retrieval `rerank_minilm` top 5, git `363c71b`, 65 answers
- Judge: `gemini-3.5-flash-lite`, config sha256 `63c235df2eb7` (same for both runs)
- Score: answer passes (1 or 0) on 65 questions; bootstrap 1000 resamples within each type, numpy default_rng(0), 95 % percentile range

## Decision

**A stays**: clearly worse on: multi_section.

| Pass rate A | Pass rate B | Mean delta (B - A) | 95 % range | Wins / losses / ties |
|---|---|---|---|---|
| 0.308 | 0.446 | +0.138 | [+0.0154, +0.2462] | 15 / 6 / 44 |

Rule: B replaces A only if the lower end of the range is above 0 and no type is clearly worse (mean delta <= -0.05 and more losses than wins). A win is a question B passes and A does not.

Answer passes: on-corpus, the answer is faithful, its citations are correct, it is relevant, and it does not say "not covered". Off-corpus, it says "not covered" and claims nothing the evidence does not support.

## By question type

| Type | n | Pass rate A | Pass rate B | Mean delta | W / L / T | Clearly worse |
|---|---|---|---|---|---|---|
| factual | 10 | 0.000 | 0.600 | +0.600 | 6 / 0 / 4 | no |
| paraphrased | 10 | 0.300 | 0.400 | +0.100 | 2 / 1 / 7 | no |
| cross_paper | 8 | 0.000 | 0.000 | +0.000 | 0 / 0 / 8 | no |
| table | 8 | 0.125 | 0.125 | +0.000 | 1 / 1 / 6 | no |
| multi_section | 9 | 0.333 | 0.000 | -0.333 | 0 / 3 / 6 | yes |
| off_corpus | 20 | 0.650 | 0.900 | +0.250 | 6 / 1 / 13 | no |

## Rates

| Rate | A: v2_qwen3-0.6b | B: occ_occ-rag-0.6b |
|---|---|---|
| Answer passes, all questions | 31 % | 45 % |
| Answer passes, on-corpus | 16 % | 24 % |
| Answer passes, off-corpus | 65 % | 90 % |
| Faithful, on-corpus | 36 % | 56 % |
| Citations correct, on-corpus | 33 % | 53 % |
| Relevant, on-corpus | 58 % | 56 % |
| Faithful, off-corpus | 65 % | 95 % |
| Says not covered, off-corpus (correct) | 75 % | 90 % |
| Says not covered, on-corpus (false) | 47 % | 33 % |
| Citation rule passed, all | 94 % | 89 % |
| Citation rule passed, on-corpus | 93 % | 84 % |
| Citation rule passed, off-corpus | 95 % | 100 % |
| Answer time ms, median / 90th percentile | 12192 / 17181 | 31586 / 60597 |
| Time to first token ms, median / 90th percentile | 7551 / 11238 | 7419 / 10146 |

On-corpus and off-corpus rows use only that group's questions. The answer times are the generator's own and depend on the machine.
