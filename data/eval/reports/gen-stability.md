# Judge stability: gemini-3.5-flash-lite on v2_qwen3-0.6b

Note: the judge is an LLM (Gemini), checked only against Claude's ratings (also an LLM); there is no human rater. The golden set is LLM-labelled (Claude), not human-verified.

- Sample: 20 answers, seed 0, judged a second time at temperature 0; the first pass is the stored judgement file.
- Second-pass errors (not counted): 0

| Criterion | n | Identical | Share identical |
|---|---|---|---|
| faithful | 20 | 17 | 85 % |
| citations_correct | 20 | 18 | 90 % |
| relevant | 20 | 18 | 90 % |
| says_not_covered | 20 | 20 | 100 % |
| all four criteria | 20 | 15 | 75 % |
