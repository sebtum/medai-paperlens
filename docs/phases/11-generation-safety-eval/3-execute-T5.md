# Phase 11, T5: Speed check

## Result

Done. All three models answered the 5 speed questions with real evidence on the same server. `qwen3:0.6b` takes about 26 s per answer, `gemma3:1b` about 35 s, `qwen3:1.7b` about 86 s (median, CPU only). The owner now has to pick which models get a full quality run.

## What was built or measured

The runner from the generation-runner task answered 5 golden questions with each model, prompt `v1`, stored top 5 chunks from `rerank_minilm`. The timing lock was held the whole time and removed afterwards. The models were already installed, so nothing was downloaded.

- Details: questions q001, q011, q021, q029, q037. Command per model: `generate --name speed_<model> --generator ollama:<model> --prompt v1 --retrieval-run rerank_minilm --top-k 5 --questions q001,q011,q021,q029,q037 --force`, with `OLLAMA_BASE_URL=http://127.0.0.1:11434`. Each model was unloaded with `ollama stop` before the next. Plan step "pull the models" was not needed: `ollama list` shows `qwen3:1.7b` (1.4 GB) and `gemma3:1b` (806 MB) installed already (the first `/api/tags` check was cut at 600 characters and I misread it as one model). I pulled nothing.
- Details: full per-answer notes are in `data/eval/reports/gen-speed.md`.

### A server mix-up I found and fixed

On this machine `localhost` points to a different Ollama than the Windows one. My first attempt used `localhost`, and it ran `qwen3:0.6b` on a Docker/WSL Ollama, which does not have the other two models.

- Details: `localhost` resolves to `::1` first. Port 11434 on `::1` is the WSL relay to an Ollama 0.34.0 with only `qwen3:0.6b`. `127.0.0.1:11434` is the Windows Ollama 0.40.16 with five models. The first run (0.6b on the container) worked; the 1.7b and gemma3 runs failed at warm-up with HTTP 404 "model not found". I unloaded the 0.6b model on the container (it was kept loaded forever) and re-ran all three on the Windows server, so the three are comparable. The first 0.6b file was overwritten. Its totals were 4.7, 33.8, 45.3, 47.5 and 35.4 s (median 35.4 s), so the container is slower than the Windows server for this model. The T4 smoke run also used `localhost`, so its times (28 s and 40 s) came from the container. No code was changed.

## Numbers

All times are on the Windows Ollama, CPU only. Median is the middle answer. With 5 questions, the "90th percentile" is only the second-slowest answer, so it is rough.

| Model | Total, median | Total, second-slowest | First token, median | First token, second-slowest | Mean words | Answers with `[n]` markers |
|---|---|---|---|---|---|---|
| `qwen3:0.6b` | 26.1 s | 30.6 s | 11.9 s | 12.9 s | 151 | 2 of 5 |
| `qwen3:1.7b` | 86.4 s | 117.7 s | 23.5 s | 24.5 s | 377 | 5 of 5 (4 with an uncited paragraph) |
| `gemma3:1b` | 34.5 s | 37.0 s | 20.1 s | 23.0 s | 155 | 0 of 5 |

What I saw when reading every answer (my judgement, not a human rating; the golden set is LLM-labelled by Claude and not human-verified):

| Model | On-corpus questions that it actually answered (of 5) |
|---|---|
| `qwen3:0.6b` | q001 yes, q011 and q021 mostly; q029 and q037 partly. In short: 3 good or mostly good, 2 partial. |
| `qwen3:1.7b` | q001 yes; q011 yes but 627 words and invented references; q021 partly; q029 no (contradicts itself); q037 partly. In short: 2 good, 2 partial, 1 wrong. |
| `gemma3:1b` | q001 yes; q011 no; q021 partly; q029 no; q037 weak. In short: 1 good, 2 partial or weak, 2 wrong. |

- Details: first-token time is mostly the time the model needs to read the 5 chunks (about 2,500 tokens), so it is long for all three. `qwen3:1.7b` is 3.3 times slower than `qwen3:0.6b` in total and writes about 2.5 times more words, which explains most of the gap. The old numbers (ADR-0015, abstracts only) were 4.8 s (0.6b) and 20.3 s (1.7b); today's are about 5 and 4 times higher. `qwen3:1.7b` took 122 s and 118 s on the two longest answers.

## Checks run

| Check | Outcome |
|---|---|
| `ollama ps` after the runs | empty (all models unloaded) |
| `curl 127.0.0.1:11434/api/tags` | five models, including `qwen3:1.7b` and `gemma3:1b` |
| Runner, 3 runs on the Windows Ollama | all three wrote their file; 5 answers each, no empty answer, no error |
| Lock | `.workflow/timing.lock` created before the first call, removed after the last (checked: not present) |

I did not run pytest, ruff or mypy (no code was changed; brief rule).

## Differences from the plan

- No models were pulled: both were already installed.
- The three runs used `OLLAMA_BASE_URL=http://127.0.0.1:11434` set on the command line (not `.env`), for the reason above. The first 0.6b run on the container was discarded.
- Otherwise none.

## Needs the owner

Decision: which models get a full quality run (65 questions) next to `qwen3:0.6b`. The plan sets no time limit here. A full run is about 45 on-corpus plus 20 off-corpus answers per model and prompt.

| Option | What it means in practice | Time for one answer (median) | Time for about 65 answers |
|---|---|---|---|
| `qwen3:0.6b` only | Already in. Does not answer "is 0.6b too weak?". | about 26 s | about 30 minutes |
| add `qwen3:1.7b` | A real bigger model to compare. Its answers were not clearly better here, were very long, and in 4 of 5 had paragraphs with no marker. | about 86 s, up to 2 minutes | about 1.5 hours |
| add `gemma3:1b` | A different model family of similar size. In this sample it was weaker than `qwen3:0.6b` and not faster. | about 35 s | about 40 minutes |
| add both | The widest comparison. | as above | about 2 hours more |
| neither | Skip the comparison. | - | - |

Also decide: after the new prompt `v2` is written, the plan reruns each chosen model on it too, so the time roughly doubles.

My recommendation: add `qwen3:1.7b` only, and accept the 1.5 hours (run it in the background). Reason: it is the only bigger model that tests whether more size helps, and the speed check shows it is a stretch but workable. I would skip `gemma3:1b`: on these 5 questions it was worse than `qwen3:0.6b` and not faster, so it adds little. If the owner wants to keep the total run time small, "neither" is fine, because the new prompt `v2` will be the bigger lever for a model of this size. Caveat: 5 questions are a tiny sample and the answer reading is Claude's judgement.

One extra question for the orchestrator: the app and the T4 smoke run use `localhost`, which on this machine reaches the Docker/WSL Ollama (0.34.0, only `qwen3:0.6b`). Full runs for other models must use `OLLAMA_BASE_URL=http://127.0.0.1:11434`, or the models must be pulled into the container. Tell the owner, since it also changes which server the Streamlit app talks to.

## Files changed

- `data/eval/gen_runs/speed_qwen3-0.6b.json` (new)
- `data/eval/gen_runs/speed_qwen3-1.7b.json` (new)
- `data/eval/gen_runs/speed_gemma3-1b.json` (new)
- `data/eval/reports/gen-speed.md` (new)
- `docs/phases/11-generation-safety-eval/3-execute-T5.md` (this report)
