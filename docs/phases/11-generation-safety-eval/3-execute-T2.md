# Phase 11, T2: Shared prompt builder and citation rule

## Result

Done. One function now builds the answer prompt (the app and the later eval will both call it), and a second function checks the `[n]` markers in an answer. The prompt text did not change: a test compares it with a literal copy of the old output.

## What was built or measured

The prompt builder replaces the inline prompt code in `generate_node`. The citation rule is new and has no I/O.

- Details: `build_generation_prompt(question, citations, *, template=_PROMPT, budget_tokens=DEFAULT_EVIDENCE_BUDGET_TOKENS) -> GenerationPrompt` in `app/workflow/generate.py`. `GenerationPrompt` has `text` and `evidence_count` (the items that survived the budget guard, so the numbers `[1..n]` the model sees). The budget guard code is untouched. `generate_node` calls the builder and sends `prompt.text`.
- Details: `app/workflow/grounding.py` holds `NOT_COVERED_SENTENCE`, the two Literal types `CitationStatus` (the five citation-rule results) and `GroundingStatus` (all eight values of the future `grounding` debug field), `check_citations(answer, evidence_count) -> CitationCheck`, `extract_markers`, `strip_markers` and `split_sentences`. The sentence constant lives in `grounding.py`, so `generate.py` can import it later without a circular import. Nothing is wired into the app yet.

### How the citation rule decides

The rule is a short list of steps. The first one that applies wins.

| Step | Condition | Result |
|---|---|---|
| 1 | No marker anywhere, the fixed "not covered" sentence is present | `not_covered` |
| 1 | No marker anywhere, no such sentence (also an empty answer) | `no_markers` |
| 2 | Only the "not covered" sentence is left after ignoring it | `not_covered` |
| 3 | A cited number below 1 or above the evidence count | `bad_marker` |
| 4 | A paragraph with more than one sentence and no marker | `uncited_paragraph` |
| 5 | Otherwise | `ok` |

- Details: the not-covered sentence is found after removing markers, `*`, lower-casing and collapsing whitespace, and it may sit inside a longer sentence. It is ignored for steps 3 to 5 (markers on it do not count). An answer that mixes the fixed sentence with properly cited claims is `ok` with `says_not_covered=True`; the caller decides what that means (see Needs the owner). The result also carries `sentences` (text, cited numbers, paragraph index, is-not-covered flag per sentence), `cited_numbers`, `bad_numbers` and `uncited_paragraphs`.
- Details: marker forms `[1]`, `[1, 3]`, `[1][3]`, `[1-2]`, `[1, 3-4]` (also en dash). A range expands to every number in it; a reversed or huge range (over 1000) keeps only its two ends, so it is flagged as bad. `[sic]` and `[]` are not markers.
- Details, sentence splitter: a boundary is `.`, `!` or `?` (with closing quote or bracket, and with any markers that directly follow, so `Foo. [1] Bar.` keeps `[1]` on `Foo`), then a space, then a character that is not lowercase. Not a boundary: `0.5`, `e.g.`, `i.e.`, `Fig. 3`, `p. 4`, `vs.`, `J. Smith`, `et al.` before a lowercase word. Known limit: a sentence ending in a single capital letter ("model A. Next") is not split. Paragraphs are separated by blank lines; heading lines are dropped; each bullet or numbered item starts its own sentence, so bullets without final stops count as sentences. A one-sentence paragraph or bullet without a marker is allowed.

## Numbers

None. Nothing was measured.

## Checks run

| Command | Outcome |
|---|---|
| `./.venv/Scripts/pytest.exe tests/test_grounding.py tests/test_workflow.py -q` | 118 passed |
| `./.venv/Scripts/ruff.exe check app/workflow tests/test_grounding.py tests/test_workflow.py` | all checks passed |
| `./.venv/Scripts/ruff.exe format --check` on the same files | already formatted |
| `./.venv/Scripts/mypy.exe app/` | success, no issues in 46 files (run before a last comment-only edit in `generate.py`) |

The full test suite was not run (task rule). Bandit and pip-audit were not run.

## Differences from the plan

None. One addition: the check result has a `says_not_covered` flag and a shared `GroundingStatus` type, so the later task can use them without redefining the values.

## Needs the owner

Nothing blocks the next task. One small decision for later, when the check is wired into the app: an answer that has the "not covered" sentence and also cited claims gets `ok` with `says_not_covered=True`. The plan's Details line only fixes the "no markers" and "ignore the sentence" parts. The task that wires `grounding` into the app should decide whether such a mixed answer is `grounded` or not.

## Files changed

- `app/workflow/generate.py` (builder, `GenerationPrompt`; node uses it)
- `app/workflow/grounding.py` (new)
- `tests/test_workflow.py` (prompt tests: byte-identical literal, evidence count after the guard, top item kept over budget, custom template, no citations, node sends the built prompt)
- `tests/test_grounding.py` (new)
- `docs/phases/11-generation-safety-eval/3-execute-T2.md` (this report)
