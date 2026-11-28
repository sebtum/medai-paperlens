# Reasoning box and "not covered" note in the web page (T23)

Done. The page shows the model's reasoning in a closed fold-out box and a neutral note when the papers do not cover a question. It was not checked in a real browser.

## Result

The reasoning is visible on demand and never replaces the answer.

- Details: the box labelled "Reasoning" fills while the answer is generated and stays after a page rerun. It is shown as plain text. A new question or a failed request clears it. Refused questions show no box.

## What was built or measured

Two smaller changes follow from having two models.

- Details: "not covered" answers show "The papers do not cover this question." instead of the yellow "Not grounded" warning. The loading message names the model that is not ready, and the caption shows both models when they differ.

## Checks run

The page tests passed, using a simulated page and a fake server.

- Details: `tests/test_ui_client.py` 57 passed; `ruff check` and `ruff format --check` clean. Rendering was checked with Streamlit's test tool (`AppTest`) only. The browser step of the manual test plan is still open.

## Differences from the plan

The model name fix in the loading message was added.

- Details: when a request fails mid-stream, the half-written answer is now removed. While a second question runs, the previous result can still show, faded; the old answer already behaved this way.

## Needs the owner

Nothing.

## Files changed

- `ui/app.py`, `tests/test_ui_client.py`
