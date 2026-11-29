# Judge agreement with Claude's ratings: gemini-3.5-flash-lite

Note: the judge is an LLM (Gemini), checked only against Claude's ratings (also an LLM); there is no human rater. The golden set is LLM-labelled (Claude), not human-verified.

- Rated answers: 40 (12 off-corpus) from runs `v1_qwen3-0.6b`, `v2_qwen3-0.6b`, `v2_qwen3-1.7b`
- Raters: the Gemini judge and Claude, rating blind on the same four criteria. Neither is a human.
- Kappa: agreement after removing agreement by chance (1 = perfect, 0 = chance). Range: bootstrap 95 % percentile range, 1000 resamples, seed 0. Undefined when one rater gives the same answer for every item; it is then not reported as 0.

| Criterion | n | Kappa | 95 % range | Raw agreement |
|---|---|---|---|---|
| faithful | 40 | +0.61 | [+0.29, +0.84] | 82 % |
| citations_correct | 40 | +0.76 | [+0.52, +0.95] | 90 % |
| relevant | 40 | +0.41 | [+0.18, +0.66] | 72 % |
| says_not_covered | 40 | +0.93 | [+0.73, +1.00] | 98 % |
| answer_passes | 40 | +0.73 | [+0.38, +1.00] | 92 % |

## Disagreements

| Run | Question | Criterion | Claude | Judge |
|---|---|---|---|---|
| `v1_qwen3-0.6b` | q005 | faithful | no | yes |
| `v1_qwen3-0.6b` | q005 | answer_passes | no | yes |
| `v2_qwen3-1.7b` | q010 | faithful | yes | no |
| `v2_qwen3-1.7b` | q010 | citations_correct | yes | no |
| `v2_qwen3-1.7b` | q010 | relevant | no | yes |
| `v2_qwen3-0.6b` | q013 | faithful | yes | no |
| `v1_qwen3-0.6b` | q017 | relevant | no | yes |
| `v2_qwen3-0.6b` | q022 | faithful | yes | no |
| `v2_qwen3-0.6b` | q022 | citations_correct | yes | no |
| `v2_qwen3-1.7b` | q023 | citations_correct | no | yes |
| `v2_qwen3-1.7b` | q023 | answer_passes | no | yes |
| `v1_qwen3-0.6b` | q040 | faithful | no | yes |
| `v2_qwen3-1.7b` | q044 | faithful | no | yes |
| `v2_qwen3-1.7b` | q044 | answer_passes | no | yes |
| `v2_qwen3-1.7b` | q047 | relevant | no | yes |
| `v1_qwen3-0.6b` | q052 | relevant | no | yes |
| `v2_qwen3-0.6b` | q054 | relevant | no | yes |
| `v2_qwen3-1.7b` | q057 | relevant | no | yes |
| `v1_qwen3-0.6b` | q058 | relevant | no | yes |
| `v2_qwen3-1.7b` | q061 | faithful | no | yes |
| `v2_qwen3-1.7b` | q061 | citations_correct | no | yes |
| `v2_qwen3-1.7b` | q061 | relevant | no | yes |
| `v2_qwen3-1.7b` | q061 | says_not_covered | yes | no |
| `v1_qwen3-0.6b` | q062 | relevant | no | yes |
| `v2_qwen3-1.7b` | q064 | relevant | no | yes |
| `v1_qwen3-0.6b` | q065 | relevant | no | yes |
