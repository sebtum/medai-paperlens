# Support check spike: two NLI candidates

Written 2026-11-24 by Claude (task T12). Sets and ratings in this phase are LLM-made (written or rated by Claude or the Gemini judge), not human-verified. This spike uses no golden set and no ratings: it only loads two models and measures sizes, load time and chunk length. It contains no chunk text.

Both models load, run on this machine's CPU and score a pair. Both are Apache 2.0. No premise (stored chunk) is longer than 512 tokens, so the 512-token cut hardly ever bites.

## What was measured

NLI means natural language inference: the model reads a premise (here the cited chunk) and a hypothesis (here one sentence of the answer) and says "entailment" (the premise implies the sentence), "neutral" or "contradiction". Both candidates are used through the sentence-transformers `CrossEncoder`, so no new dependency is needed.

| | nli-deberta-v3-xsmall | nli-deberta-v3-small |
|---|---|---|
| Full name | `cross-encoder/nli-deberta-v3-xsmall` | `cross-encoder/nli-deberta-v3-small` |
| Licence (Hugging Face model card) | Apache 2.0 | Apache 2.0 |
| Weights file (`model.safetensors`) | 283 MB (270 MiB) | 568 MB (541 MiB) |
| Disk used in the local cache (weights plus tokenizer) | 294 MB | 579 MB |
| Load time, first time (includes the download) | 175 s | 346 s |
| Load time, from the local cache | 9.2 s | 8.5 s |
| Time to score 30 pairs (short test pairs, after loading) | 0.72 s | 0.94 s |
| Output classes (from the model config) | contradiction, entailment, neutral | contradiction, entailment, neutral |
| Share of premises longer than 512 tokens | 0.0 % (0 of 595) | 0.0 % (0 of 595) |

Details:
- The first-load time is dominated by the network download from Hugging Face, so it says little about the model. The cached load time is one run each, on a CPU shared with other work, so treat it as a rough figure. The timing lock file was held during the run.
- The 30-pair time used invented sentences of about 10 words, and `CrossEncoder` with `max_length=512`. It is a smoke figure, not the per-answer time. That time (median and 90th percentile, after a warm-up) is measured in the later support-check measurement task.
- The model output is raw scores (logits), not probabilities. `SupportChecker` turns them into probabilities with a softmax before it labels a sentence and computes the top-two gap. Class order in the output is read from `config.id2label`.
- Both models share one tokenizer (same `spm.model`), so the token counts below are identical for both.

## Premise length

The premises are the 595 chunk texts stored in the Qdrant collection `papers` (all 10 papers), read locally in memory. No text was written anywhere.

| Premise length in tokens (the chunk alone) | Value |
|---|---|
| Median | 312 |
| 90th percentile | 434 |
| Longest | 480 |
| Share over 512 | 0.0 % |

The pair (chunk plus sentence) must fit in 512 tokens, including 3 special tokens. So a long sentence can still push a long chunk over the limit. Share of chunks that would be cut, by sentence length:

| Sentence length (tokens) | Chunks cut |
|---|---|
| up to 29 | 0.0 % |
| 30 | 0.2 % (1 chunk) |
| 40 | 0.8 % |
| 60 | 5.7 % |

Details: the chunker keeps chunks under its own token budget, which is why none reaches 512. The tokenizer cuts the longer of the two texts first, which is the chunk, so the sentence is never cut. Typical answer sentences are 20 to 40 tokens, so cuts are rare. If one happens, the end of a long chunk is not read.

## What this does not say

- Which model judges support better. That needs the answers rated by the judge and by Claude, and is the later support-check measurement task. Nothing here is a quality number.
- One end-to-end check with the xsmall model on two invented sentences gave "entailment" for a correct claim (probability 0.97) and "contradiction" for a wrong one. That is a smoke test of the code path, not evidence of accuracy.

## Reproduce

The one-off script is not in the repository. It loads each model with `CrossEncoder(name, max_length=512)`, reads the stored chunk texts with a Qdrant scroll over `papers` (payload key `text`), counts tokens with the model tokenizer, and prints only numbers.
