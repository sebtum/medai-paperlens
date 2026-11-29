import asyncio
import json
import os
import time
from collections.abc import Iterable, Iterator
from typing import Any, Literal, NotRequired, TypedDict

import httpx
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

API_BASE_URL: str = os.environ.get("API_BASE_URL", "http://localhost:8000")
QUERY_ENDPOINT: str = f"{API_BASE_URL}/query"
STREAM_ENDPOINT: str = f"{API_BASE_URL}/query/stream"
HEALTH_ENDPOINT: str = f"{API_BASE_URL}/health"
MODEL_STATUS_ENDPOINT: str = f"{API_BASE_URL}/model/status"
REQUEST_TIMEOUT: float = 300.0

_ERR_CONNECT = "connect_error"
_ERR_TIMEOUT = "timeout"
_ERR_HTTP = "http_error"

_REASONING_LABEL = "Reasoning"
_NOT_COVERED_NOTE = "The papers do not cover this question."


class CitationData(TypedDict):
    title: str
    authors: list[str]
    year: int
    doi: str | None
    excerpt: str
    # Optional: absent in responses for abstract-only / legacy points.
    paper_id: NotRequired[str | None]
    section: NotRequired[str | None]
    page: NotRequired[int | None]
    chunk_index: NotRequired[int | None]


class QueryResult(TypedDict):
    answer: str
    citations: list[CitationData]
    confidence: float
    grounded: bool
    debug: dict[str, Any]


class ModelStatus(TypedDict):
    warm: bool
    model: str
    estimated_warmup_seconds: int | None
    # Optional: absent when the backend has no separate answer model to report.
    answer_model: NotRequired[str]
    answer_model_warm: NotRequired[bool]


async def check_backend_health() -> bool:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(HEALTH_ENDPOINT)
            return response.status_code == 200
    except httpx.ConnectError, httpx.TimeoutException:
        return False


async def check_model_status() -> ModelStatus | None:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(MODEL_STATUS_ENDPOINT)
            response.raise_for_status()
            return response.json()
    except httpx.ConnectError, httpx.TimeoutException, httpx.HTTPStatusError:
        return None


async def call_query_api(
    question: str,
    score_threshold: float = 0.6,
) -> tuple[QueryResult | None, str | None]:
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(connect=30.0, read=None, write=30.0, pool=30.0)
        ) as client:
            response = await client.post(
                QUERY_ENDPOINT,
                json={"question": question, "score_threshold": score_threshold},
            )
            response.raise_for_status()
            return response.json(), None
    except httpx.ConnectError:
        return None, _ERR_CONNECT
    except httpx.TimeoutException:
        return None, _ERR_TIMEOUT
    except httpx.HTTPStatusError:
        return None, _ERR_HTTP


def parse_sse_lines(lines: Iterable[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Parse SSE text lines into ``(event, json_payload)`` pairs.

    Comment lines (keepalives) and events without data are ignored.
    """
    event = "message"
    data: list[str] = []
    for line in lines:
        if line == "":
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith(":"):
            continue
        else:
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                event = value
            elif field == "data":
                data.append(value)
    if data:
        yield event, json.loads("\n".join(data))


def stream_query_api(
    question: str,
    score_threshold: float = 0.6,
    transport: httpx.BaseTransport | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield SSE events from ``POST /query/stream``.

    Transport failures are yielded as a final ``("client_error", {"error": code})``
    event so the caller can pass the code to ``render_error``.
    """
    try:
        with (
            httpx.Client(
                timeout=httpx.Timeout(connect=30.0, read=None, write=30.0, pool=30.0),
                transport=transport,
            ) as client,
            client.stream(
                "POST",
                STREAM_ENDPOINT,
                json={"question": question, "score_threshold": score_threshold},
            ) as response,
        ):
            response.raise_for_status()
            yield from parse_sse_lines(response.iter_lines())
    except httpx.ConnectError:
        yield "client_error", {"error": _ERR_CONNECT}
    except httpx.TimeoutException:
        yield "client_error", {"error": _ERR_TIMEOUT}
    except httpx.HTTPStatusError, httpx.TransportError, json.JSONDecodeError:
        yield "client_error", {"error": _ERR_HTTP}


_STEP_LABELS: dict[str, str] = {
    "classify": "Checking query",
    "rewrite": "Rewriting query",
    "retrieve": "Retrieving papers",
    "rerank": "Reranking passages",
    "generate": "Generating answer",
    "validate": "Validating grounding",
}


def _reasoning_slot(parent: DeltaGenerator) -> DeltaGenerator:
    """Put the collapsed "Reasoning" box into ``parent``; return its text slot.

    Write to the slot with ``.text()`` only: the reasoning is untrusted model
    output that quotes paper text, so it gets no markdown or HTML.
    """
    return parent.expander(_REASONING_LABEL, expanded=False).empty()


def run_streamed_query(
    question: str, score_threshold: float
) -> tuple[QueryResult | None, str | None, str]:
    """Render the live stream; return the final result, error code and reasoning.

    The live reasoning and answer are removed when the stream ends: the caller
    renders them again from the ``final`` event, which is authoritative.
    """
    result: QueryResult | None = None
    error: str | None = None
    lines: list[str] = []
    text = ""
    reasoning = ""
    reasoning_text: DeltaGenerator | None = None
    status = st.status("Querying…", expanded=True)
    # Outside the status box: Streamlit forbids an expander inside an expander.
    reasoning_box = st.empty()
    answer_box = st.empty()
    with status:
        steps_box = st.empty()
        citations_box = st.empty()
        for event, payload in stream_query_api(question, score_threshold):
            if event == "step_start":
                label = _STEP_LABELS.get(payload["node"], payload["node"])
                lines.append(f"⏳ {label}…")
                steps_box.markdown("\n\n".join(lines))
            elif event == "step_end":
                label = _STEP_LABELS.get(payload["node"], payload["node"])
                lines[-1] = f"✅ {label} ({payload['elapsed_ms'] / 1000:.1f} s)"
                steps_box.markdown("\n\n".join(lines))
            elif event == "citations":
                found = [citation_summary(c) for c in payload["citations"]]
                citations_box.markdown(
                    f"**{len(found)} passages found:** " + "; ".join(found)
                    if found
                    else "No passages found."
                )
            elif event == "reasoning":
                reasoning += payload["text"]
                if reasoning_text is None:
                    reasoning_text = _reasoning_slot(reasoning_box)
                reasoning_text.text(reasoning)
            elif event == "token":
                text += payload["text"]
                answer_box.markdown(text)
            elif event == "final":
                result = QueryResult(**payload)  # type: ignore[typeddict-item]
            elif event == "client_error":
                error = payload["error"]
        if result is None and error is None:
            error = _ERR_HTTP
        status.update(
            label="Done" if error is None else "Failed",
            state="complete" if error is None else "error",
            expanded=False,
        )
    reasoning_box.empty()
    answer_box.empty()
    return result, error, reasoning


def pending_model(model_status: ModelStatus) -> str:
    """Name of the model a not-warm backend is waiting for.

    ``warm`` covers both models. If the answer model is not reported as cold, the
    model that is not ready is ``model``.
    """
    if model_status.get("answer_model_warm") is False:
        return model_status.get("answer_model") or model_status["model"]
    return model_status["model"]


def loading_text(model_status: ModelStatus) -> str:
    est = model_status["estimated_warmup_seconds"]
    est_text = f" (~{est // 60} min)" if est is not None else ""
    return f"Model '{pending_model(model_status)}' is loading{est_text}"


def model_caption(model_status: ModelStatus) -> str:
    """Name the model, or both models when the answer model differs."""
    model = model_status["model"]
    answer_model = model_status.get("answer_model")
    if answer_model and answer_model != model:
        return f"Rewrite model: `{model}`, answer model: `{answer_model}`"
    return f"Model: `{model}`"


def _build_spinner_text(model_status: ModelStatus | None) -> str:
    if model_status is None or model_status["warm"]:
        return "Querying…"
    return f"{loading_text(model_status)} — please wait…"


@st.cache_data(ttl=10)
def _cached_backend_health() -> bool:
    return asyncio.run(check_backend_health())


def confidence_text(confidence: float) -> str:
    """Label for the top retrieval score; it is a similarity, not a probability."""
    return f"Top similarity score: {confidence:.0%} (not calibrated)"


def render_confidence_indicator(confidence: float) -> None:
    st.progress(confidence, text=confidence_text(confidence))


def citation_summary(citation: CitationData) -> str:
    """Short ``title — section`` text for the live citations line."""
    section = citation.get("section")
    return f"{citation['title']} — {section}" if section else citation["title"]


def citation_label(citation: CitationData, index: int) -> str:
    """Card label ``n. title (year) — section, p. page``; missing parts are left out."""
    label = f"{index}. {citation['title']} ({citation['year']})"
    where: list[str] = []
    if section := citation.get("section"):
        where.append(section)
    page = citation.get("page")
    if page is not None:
        where.append(f"p. {page}")
    if where:
        label += " — " + ", ".join(where)
    return label


def render_citation_card(citation: CitationData, index: int) -> None:
    authors_str = ", ".join(citation["authors"]) if citation["authors"] else "Unknown"
    with st.expander(citation_label(citation, index)):
        st.write(f"**Authors:** {authors_str}")
        if citation["doi"]:
            st.write(f"**DOI:** {citation['doi']}")
        st.write(f"**Excerpt:** {citation['excerpt']}")


def render_citations(citations: list[CitationData]) -> None:
    st.subheader("Citations")
    if not citations:
        st.info("No citations found for this query.")
        return
    for i, citation in enumerate(citations, start=1):
        render_citation_card(citation, i)


def grounding_badge(
    result: QueryResult,
) -> tuple[Literal["success", "info", "warning"], str]:
    """Kind and text of the note above the answer.

    A "not covered" answer is a correct outcome, so it gets a neutral note.
    """
    if result["grounded"]:
        return "success", "Grounded"
    if result["debug"].get("grounding") == "not_covered":
        return "info", _NOT_COVERED_NOTE
    return "warning", "Not grounded"


def render_reasoning(reasoning: str) -> None:
    """Collapsed box with the model's reasoning; nothing when there is none."""
    if reasoning:
        _reasoning_slot(st.empty()).text(reasoning)


def render_answer_section(result: QueryResult, reasoning: str = "") -> None:
    kind, note = grounding_badge(result)
    show_note = {"success": st.success, "info": st.info, "warning": st.warning}[kind]
    show_note(note)
    render_confidence_indicator(result["confidence"])
    render_reasoning(reasoning)
    st.subheader("Answer")
    st.write(result["answer"])


def render_refusal(result: QueryResult) -> None:
    st.error(
        "This query was identified as a request for personal medical advice. "
        "MedAI PaperLens provides literature summaries only — not clinical guidance."
    )
    st.write(result["answer"])


def render_error(error_type: str) -> None:
    if error_type == _ERR_CONNECT:
        st.error(
            f"Backend not reachable. "
            f"Check that the API server is running at {API_BASE_URL}."
        )
    elif error_type == _ERR_TIMEOUT:
        st.warning(
            "Request timed out. Ollama may still be loading the model — "
            "please try again in a moment."
        )
    else:
        st.error("The backend returned an unexpected error. Check the server logs.")


def _chat_zone() -> None:
    status = asyncio.run(check_model_status())
    was_warm = st.session_state.get("model_warm", False)
    is_warm = status is not None and status["warm"]
    st.session_state["model_warm"] = is_warm

    if status is None:
        st.warning("Cannot determine model status. Retrying…")
        if was_warm:
            st.rerun()
        return

    if not status["warm"]:
        if was_warm:
            st.rerun()
        st.info(f"{loading_text(status)}. Chat will be available when ready.")
        return

    # Model is warm — stop polling (a timer rerun would interrupt the stream)
    if not was_warm:
        st.rerun()
    st.caption(model_caption(status))
    with st.form("query_form"):
        question = st.text_area(
            "Research question",
            placeholder=("e.g. What methods are used for chest X-ray classification?"),
            height=100,
        )
        score_threshold = st.slider(
            "Relevance threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.05,
            help=(
                "Minimum similarity score for retrieved papers"
                " (lower = more results, higher = stricter)"
            ),
        )
        submitted = st.form_submit_button("Search")

    if submitted and question.strip():
        st.session_state["result"] = None
        st.session_state["error"] = None
        st.session_state["reasoning"] = ""
        start = time.monotonic()
        result, error, reasoning = run_streamed_query(question.strip(), score_threshold)
        st.session_state["result"] = result
        st.session_state["error"] = error
        st.session_state["reasoning"] = reasoning if error is None else ""
        st.session_state["elapsed"] = time.monotonic() - start
    elif submitted:
        st.warning("Please enter a research question.")

    result: QueryResult | None = st.session_state.get("result")
    error: str | None = st.session_state.get("error")
    elapsed: float | None = st.session_state.get("elapsed")

    if error is not None:
        render_error(error)
    elif result is not None:
        if result["debug"].get("route") == "unsafe_medical_advice":
            render_refusal(result)
        else:
            render_answer_section(result, st.session_state.get("reasoning", ""))
            render_citations(result["citations"])

    if elapsed is not None and error != _ERR_CONNECT:
        st.caption(f"Response time: {elapsed:.1f} s")

    debug_data: dict[str, Any] = (
        result.get("debug", {}) if isinstance(result, dict) else {}
    )
    if debug_data:
        route = debug_data.get("route", "unknown")
        rewritten = debug_data.get("rewritten", "")
        with st.expander("Debug", expanded=False):
            st.write(f"**Route:** `{route}`")
            if rewritten:
                st.write(f"**Rewritten question:** {rewritten}")
            if error:
                st.error(f"Error type: `{error}`")


def main() -> None:
    st.set_page_config(page_title="MedAI PaperLens", layout="wide")
    st.title("MedAI PaperLens")
    st.caption(
        "Citation-grounded summaries over a curated corpus of medical AI papers. "
        "Not a clinical tool — for research exploration only."
    )

    if not _cached_backend_health():
        st.error(
            f"Backend not reachable. "
            f"Start the API server at {API_BASE_URL} before using the app."
        )
        st.stop()

    # Poll model status only while the model is not warm; once warm the fragment
    # reruns only on form submit, so a timer rerun cannot interrupt a running stream.
    run_every = None if st.session_state.get("model_warm") else 5
    st.fragment(run_every=run_every)(_chat_zone)()


if __name__ == "__main__":
    main()
