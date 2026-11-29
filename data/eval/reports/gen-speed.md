# Generation speed check (Phase 11, T5)

Important: the 5 questions come from the golden set, which is LLM-labelled by Claude and not human-verified. My reading of each answer below ("answers the question" or not) is also Claude's judgement, not a human rating. Five questions is a very small sample: treat every number as rough.

## Setup

- Prompt `v1` (the frozen current prompt), retrieval run `rerank_minilm`, top 5 chunks, evidence budget 4000 tokens, `seed: 0`, `num_ctx` 8192.
- Questions: q001 (factual), q011 (paraphrased), q021 (cross-paper), q029 (table), q037 (multi-section).
- Models run one after another on the Windows Ollama (version 0.40.16, CPU only, `127.0.0.1:11434`). Each model was unloaded before the next. A timing lock kept the other agents off the CPU. One warm-up call came before the timed calls.
- Run files: `data/eval/gen_runs/speed_qwen3-0.6b.json`, `speed_qwen3-1.7b.json`, `speed_gemma3-1b.json`.
- "Time to first token" is how long the user waits before any text appears. It is mostly the time to read the 5 chunks. "Total" is the time to the end of the answer.
- With 5 questions, the 90th percentile is just the second-slowest answer. It is not a real percentile.

## Times and length

| Model | Total, median | Total, "90th percentile" (2nd slowest) | First token, median | First token, "90th" (2nd slowest) | Mean answer length |
|---|---|---|---|---|---|
| `qwen3:0.6b` | 26.1 s | 30.6 s | 11.9 s | 12.9 s | 151 words |
| `qwen3:1.7b` | 86.4 s | 117.7 s | 23.5 s | 24.5 s | 377 words |
| `gemma3:1b` | 34.5 s | 37.0 s | 20.1 s | 23.0 s | 155 words |

Per question, total time in seconds (first token in brackets):

| Question | `qwen3:0.6b` | `qwen3:1.7b` | `gemma3:1b` |
|---|---|---|---|
| q001 | 17.7 (12.9) | 32.5 (24.5) | 22.2 (20.1) |
| q011 | 30.6 (11.3) | 122.2 (23.5) | 37.4 (23.0) |
| q021 | 31.2 (11.9) | 117.7 (22.7) | 37.0 (20.0) |
| q029 | 26.1 (13.8) | 53.3 (27.3) | 27.5 (23.0) |
| q037 | 24.1 (10.8) | 86.4 (21.6) | 34.5 (18.3) |

## Citation markers (`[n]`)

| Model | Answers with at least one `[n]` marker | Rule result |
|---|---|---|
| `qwen3:0.6b` | 2 of 5 (q001, q021) | 2 ok, 3 without markers |
| `qwen3:1.7b` | 5 of 5 | 1 ok, 4 with a paragraph that has no marker |
| `gemma3:1b` | 0 of 5 | 5 without markers |

The old prompt `v1` does not ask for markers, so a low count is expected. `qwen3:1.7b` also wrote a "References" list with invented authors and years at the end of q011 (not from the evidence).

## What each answer said

Judged by Claude by reading the answer, the question and the cited sections. No paper text is copied here.

### `qwen3:0.6b`

| Q | What it said | Answers the question? |
|---|---|---|
| q001 | States beam size 3 and quotes the sentence it came from, with a correct `[1]`. | Yes |
| q011 | Describes tiling, per-tile similarity scores and averaging the top-K scores into one slide score, with zero-shot use. Mixes in segmentation and Dice score details. | Mostly yes |
| q021 | Names three studies (PathAlign, the biomedical generalist model, the radiology model), with blinding, scale and side-by-side versus independent rating. Some details look blended between studies. | Mostly yes |
| q029 | Gives "+0.055" as the F1. That is the gain over another method, not the F1 itself. Also names a method that beats the other one on other metrics. | Partly: the number is the wrong kind, the rest is mixed |
| q037 | Describes tiling with 75 percent overlap and averaging for segmentation, plus zero-shot retrieval; says little about how tiles give one slide-level class. | Partly |

### `qwen3:1.7b`

| Q | What it said | Answers the question? |
|---|---|---|
| q001 | Beam size 3, with the quoted sentence and `[1]`. A little padding. | Yes |
| q011 | A long structured answer (627 words, 122 s). The steps are right (tiles, embeddings, top-K pooling, zero-shot). Then it adds a source list with repeated titles and invented authors. | Yes, but very long and with invented references |
| q021 | Very long (605 words). Lists five items, repeats the same study more than once, and states "all studies used a 1 to 5 scale and blinding", which over-generalises. | Partly: right studies, inflated and repetitive |
| q029 | Gives "+0.055" as the F1 (a gain, not the F1), then names R2GenGPT as the higher-scoring method, which contradicts its own sentence that Gaze2Report beats it. | No |
| q037 | Detailed tiling, 75 percent overlap and averaging, correct for segmentation. The slide-level classification part is blurred together with segmentation. | Partly |

### `gemma3:1b`

| Q | What it said | Answers the question? |
|---|---|---|
| q001 | Beam size 3 with the quoted sentence. No marker. | Yes |
| q011 | Describes tiling and then pixel-level segmentation. It says it does not aggregate into one slide prediction, which is the opposite of the question; top-K pooling is missing. | No |
| q021 | Names the studies and the 1 to 5 scale, but the scale descriptions look made up, it cites a number ("0.58 errors per report") that is not about rating organisation, and it lists one study twice. | Partly |
| q029 | Reports BLEU and ROUGE style numbers that do not match the evidence, no F1. | No |
| q037 | Starts with "Okay, here's a response...", ends with an offer to elaborate, and includes odd numbers ("93, 250 and 93") for Dice, precision and recall. The idea (tiles, zero-shot, averaging) is roughly right. | Weak, partly |

Summary of my reading: on these 5 questions, all three models answer the easy factual question. `qwen3:0.6b` is about as useful as `qwen3:1.7b` on the harder ones and 3 to 4 times faster. `gemma3:1b` is weaker and not much faster than `qwen3:0.6b`.

## Earlier numbers (ADR-0015, 2026-09-15)

Measured on short abstracts as evidence, CPU only, same machine. Today's evidence is about 2,500 tokens, so answers are slower now.

| Model | Avg rewrite | Avg answer | Tokens per second |
|---|---|---|---|
| `qwen3:0.6b` (default) | 2.2 s | 4.8 s | 47 to 55 |
| `qwen3:1.7b` | 4.3 s | 20.3 s | 21 to 24 |
| `qwen3.5:4b` | 10.4 s | 38.0 s | 8 to 9 |
| `gemma3:1b` | not measured | not measured | - |

Today's median answer times (26 s, 86 s, 35 s) are about 5 times (`qwen3:0.6b`) and 4 times (`qwen3:1.7b`) higher than those older numbers. Part of this is the long evidence (the 11 to 24 s before the first token is spent reading it). Part is that the new `qwen3:1.7b` answers are much longer than the old ones.

## Server note (affects how to read the numbers)

On this machine, the name `localhost` reaches a different Ollama (version 0.34.0, in a Docker/WSL container, only `qwen3:0.6b` installed) than the Windows Ollama at `127.0.0.1` (version 0.40.16, all models). A first run of `qwen3:0.6b` through `localhost` used the container and gave totals of 4.7, 33.8, 45.3, 47.5 and 35.4 s (median 35.4 s; first token 0.3 to 24 s). That is slower than the Windows server (median 26.1 s). The three runs reported above all use the Windows Ollama (`OLLAMA_BASE_URL=http://127.0.0.1:11434`), so they are comparable. That first run file was overwritten.
