import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import Block, Node

from ui.app import (
    CitationData,
    ModelStatus,
    QueryResult,
    _build_spinner_text,
    call_query_api,
    check_backend_health,
    check_model_status,
    citation_label,
    citation_summary,
    confidence_text,
    grounding_badge,
    loading_text,
    model_caption,
    parse_sse_lines,
    pending_model,
    stream_query_api,
)

_VALID_RESULT: QueryResult = {
    "answer": "Vision transformers show strong performance on medical imaging tasks.",
    "citations": [],
    "confidence": 0.85,
    "grounded": True,
    "debug": {"route": "retrieval"},
}

_REFUSAL_RESULT: QueryResult = {
    "answer": "Literature summaries only — no medical advice.",
    "citations": [],
    "confidence": 0.0,
    "grounded": False,
    "debug": {"route": "unsafe_medical_advice"},
}

_COLD_STATUS: ModelStatus = {
    "warm": False,
    "model": "qwen3.5:4b",
    "estimated_warmup_seconds": 120,
}

_WARM_STATUS: ModelStatus = {
    "warm": True,
    "model": "qwen3.5:4b",
    "estimated_warmup_seconds": None,
}


def _make_mock_client(response_json: dict, status_code: int = 200) -> AsyncMock:
    mock_response = MagicMock()
    mock_response.json.return_value = response_json
    mock_response.status_code = status_code
    mock_response.raise_for_status = MagicMock()
    if status_code >= 400:
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "error", request=MagicMock(), response=mock_response
        )

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.post.return_value = mock_response
    mock_client.get.return_value = mock_response
    return mock_client


# --- call_query_api ---


async def test_call_query_api_returns_result_on_200() -> None:
    mock = _make_mock_client(_VALID_RESULT)
    with patch("ui.app.httpx.AsyncClient", return_value=mock):
        result, error = await call_query_api("What is AI accuracy for pneumonia?")
    assert result is not None
    assert error is None
    assert result["debug"]["route"] == "retrieval"
    assert result["confidence"] == pytest.approx(0.85)


async def test_call_query_api_returns_none_on_connect_error() -> None:
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.post.side_effect = httpx.ConnectError("refused")
    with patch("ui.app.httpx.AsyncClient", return_value=mock_client):
        result, error = await call_query_api("test question")
    assert result is None
    assert error == "connect_error"


async def test_call_query_api_returns_none_on_timeout() -> None:
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.post.side_effect = httpx.TimeoutException("timed out")
    with patch("ui.app.httpx.AsyncClient", return_value=mock_client):
        result, error = await call_query_api("test question")
    assert result is None
    assert error == "timeout"


async def test_call_query_api_returns_none_on_http_error() -> None:
    mock = _make_mock_client({}, status_code=500)
    with patch("ui.app.httpx.AsyncClient", return_value=mock):
        result, error = await call_query_api("test question")
    assert result is None
    assert error == "http_error"


async def test_call_query_api_refusal_returns_result_not_none() -> None:
    mock = _make_mock_client(_REFUSAL_RESULT)
    with patch("ui.app.httpx.AsyncClient", return_value=mock):
        result, error = await call_query_api("Should I take aspirin for my symptoms?")
    assert result is not None
    assert error is None
    assert result["debug"]["route"] == "unsafe_medical_advice"
    assert result["grounded"] is False


# --- check_backend_health ---


async def test_check_backend_health_returns_true_on_200() -> None:
    mock = _make_mock_client({"status": "ok"}, 200)
    with patch("ui.app.httpx.AsyncClient", return_value=mock):
        assert await check_backend_health() is True


async def test_check_backend_health_returns_false_on_connect_error() -> None:
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.get.side_effect = httpx.ConnectError("refused")
    with patch("ui.app.httpx.AsyncClient", return_value=mock_client):
        assert await check_backend_health() is False


# --- check_model_status ---


async def test_check_model_status_returns_cold_status() -> None:
    mock = _make_mock_client(_COLD_STATUS)
    with patch("ui.app.httpx.AsyncClient", return_value=mock):
        status = await check_model_status()
    assert status is not None
    assert status["warm"] is False
    assert status["estimated_warmup_seconds"] == 120


async def test_check_model_status_returns_warm_status() -> None:
    mock = _make_mock_client(_WARM_STATUS)
    with patch("ui.app.httpx.AsyncClient", return_value=mock):
        status = await check_model_status()
    assert status is not None
    assert status["warm"] is True
    assert status["estimated_warmup_seconds"] is None


async def test_check_model_status_returns_none_on_connect_error() -> None:
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.get.side_effect = httpx.ConnectError("refused")
    with patch("ui.app.httpx.AsyncClient", return_value=mock_client):
        assert await check_model_status() is None


async def test_check_model_status_returns_none_on_http_error() -> None:
    mock = _make_mock_client({}, status_code=500)
    with patch("ui.app.httpx.AsyncClient", return_value=mock):
        assert await check_model_status() is None


# --- _build_spinner_text ---


def test_build_spinner_text_warm_model() -> None:
    assert _build_spinner_text(_WARM_STATUS) == "Querying…"


def test_build_spinner_text_none_status() -> None:
    assert _build_spinner_text(None) == "Querying…"


def test_build_spinner_text_cold_with_estimate() -> None:
    text = _build_spinner_text(_COLD_STATUS)
    assert "qwen3.5:4b" in text
    assert "2 min" in text


def test_build_spinner_text_cold_no_estimate() -> None:
    status: ModelStatus = {
        "warm": False,
        "model": "qwen3.5:4b",
        "estimated_warmup_seconds": None,
    }
    text = _build_spinner_text(status)
    assert "qwen3.5:4b" in text
    assert "min" not in text


# --- parse_sse_lines ---


def test_parse_sse_lines_yields_event_and_json() -> None:
    lines = ["event: step_start", 'data: {"node": "rewrite"}', ""]
    assert list(parse_sse_lines(lines)) == [("step_start", {"node": "rewrite"})]


def test_parse_sse_lines_joins_multiline_data() -> None:
    lines = ["event: token", 'data: {"text":', 'data: "hi"}', ""]
    assert list(parse_sse_lines(lines)) == [("token", {"text": "hi"})]


def test_parse_sse_lines_ignores_keepalive_comments() -> None:
    lines = [": ping", "", "event: token", 'data: {"text": "a"}', "", ": ping", ""]
    assert list(parse_sse_lines(lines)) == [("token", {"text": "a"})]


def test_parse_sse_lines_flushes_event_without_trailing_blank_line() -> None:
    lines = ["event: final", 'data: {"answer": "x"}']
    assert list(parse_sse_lines(lines)) == [("final", {"answer": "x"})]


# --- stream_query_api ---


def test_stream_query_api_yields_events_in_order() -> None:
    frames = [
        ("step_start", {"node": "rewrite"}),
        (None, None),
        ("token", {"text": "hi"}),
        ("final", {"answer": "hi"}),
    ]
    body = "".join(
        ": ping" + chr(10) * 2
        if event is None
        else f"event: {event}" + chr(10) + "data: " + json.dumps(data) + chr(10) * 2
        for event, data in frames
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/query/stream"
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    events = list(stream_query_api("q", transport=httpx.MockTransport(handler)))
    assert [e for e, _ in events] == ["step_start", "token", "final"]


def test_stream_query_api_maps_http_error() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    events = list(stream_query_api("q", transport=transport))
    assert events == [("client_error", {"error": "http_error"})]


def test_stream_query_api_maps_connect_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    events = list(stream_query_api("q", transport=httpx.MockTransport(handler)))
    assert events == [("client_error", {"error": "connect_error"})]


def test_stream_query_api_maps_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    events = list(stream_query_api("q", transport=httpx.MockTransport(handler)))
    assert events == [("client_error", {"error": "timeout"})]


# --- citation labels / confidence text ---

_LEGACY_CITATION: CitationData = {
    "title": "Med-PaLM M",
    "authors": ["A. Author"],
    "year": 2023,
    "doi": None,
    "excerpt": "abstract text",
}

_CHUNK_CITATION: CitationData = {
    **_LEGACY_CITATION,
    "paper_id": "med_palm_m",
    "section": "Methods > Datasets",
    "page": 4,
    "chunk_index": 7,
}


def test_citation_label_with_section_and_page() -> None:
    assert (
        citation_label(_CHUNK_CITATION, 2)
        == "2. Med-PaLM M (2023) — Methods > Datasets, p. 4"
    )


def test_citation_label_legacy_citation_has_no_location() -> None:
    assert citation_label(_LEGACY_CITATION, 1) == "1. Med-PaLM M (2023)"


def test_citation_label_null_fields_are_left_out() -> None:
    nulls: CitationData = {**_LEGACY_CITATION, "section": None, "page": None}
    assert citation_label(nulls, 1) == "1. Med-PaLM M (2023)"


def test_citation_label_section_only_and_page_only() -> None:
    section_only: CitationData = {**_LEGACY_CITATION, "section": "Abstract"}
    page_only: CitationData = {**_LEGACY_CITATION, "page": 3}
    assert citation_label(section_only, 1) == "1. Med-PaLM M (2023) — Abstract"
    assert citation_label(page_only, 1) == "1. Med-PaLM M (2023) — p. 3"


def test_citation_summary_shows_title_and_section() -> None:
    assert citation_summary(_CHUNK_CITATION) == "Med-PaLM M — Methods > Datasets"
    assert citation_summary(_LEGACY_CITATION) == "Med-PaLM M"


def test_confidence_text_is_not_presented_as_calibrated() -> None:
    text = confidence_text(0.85)
    assert "85%" in text
    assert "similarity" in text
    assert "not calibrated" in text
    assert "Confidence" not in text


# --- model status with a separate answer model ---

_ANSWER_MODEL = "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"


def _two_model_status(*, warm: bool, answer_model_warm: bool) -> ModelStatus:
    return {
        "warm": warm,
        "model": "qwen3:0.6b",
        "estimated_warmup_seconds": None if warm else 120,
        "answer_model": _ANSWER_MODEL,
        "answer_model_warm": answer_model_warm,
    }


def test_pending_model_names_the_cold_answer_model() -> None:
    status = _two_model_status(warm=False, answer_model_warm=False)
    assert pending_model(status) == _ANSWER_MODEL
    assert loading_text(status) == f"Model '{_ANSWER_MODEL}' is loading (~2 min)"
    assert _ANSWER_MODEL in _build_spinner_text(status)
    assert "qwen3:0.6b" not in _build_spinner_text(status)


def test_pending_model_names_the_rewrite_model_when_only_it_is_cold() -> None:
    status = _two_model_status(warm=False, answer_model_warm=True)
    assert pending_model(status) == "qwen3:0.6b"
    assert _ANSWER_MODEL not in _build_spinner_text(status)


def test_pending_model_without_answer_model_fields_names_model() -> None:
    assert pending_model(_COLD_STATUS) == "qwen3.5:4b"


def test_model_caption_shows_a_differing_answer_model() -> None:
    caption = model_caption(_two_model_status(warm=True, answer_model_warm=True))
    assert "`qwen3:0.6b`" in caption
    assert f"`{_ANSWER_MODEL}`" in caption


def test_model_caption_with_one_model() -> None:
    same: ModelStatus = {**_WARM_STATUS, "answer_model": "qwen3.5:4b"}
    assert model_caption(same) == "Model: `qwen3.5:4b`"
    assert model_caption(_WARM_STATUS) == "Model: `qwen3.5:4b`"


# --- grounding badge ---

_NOT_COVERED_NOTE = "The papers do not cover this question."


def test_grounding_badge_not_covered_is_a_neutral_note() -> None:
    result: QueryResult = {
        **_VALID_RESULT,
        "grounded": False,
        "debug": {"route": "retrieval", "grounding": "not_covered"},
    }
    assert grounding_badge(result) == ("info", _NOT_COVERED_NOTE)


@pytest.mark.parametrize(
    "grounding",
    [
        "no_markers",
        "bad_marker",
        "uncited_paragraph",
        "no_evidence",
        "truncated",
        "unsupported",
        "error",
    ],
)
def test_grounding_badge_other_failures_keep_the_warning(grounding: str) -> None:
    result: QueryResult = {
        **_VALID_RESULT,
        "grounded": False,
        "debug": {"route": "retrieval", "grounding": grounding},
    }
    assert grounding_badge(result) == ("warning", "Not grounded")


def test_grounding_badge_without_grounding_key() -> None:
    not_grounded: QueryResult = {**_VALID_RESULT, "grounded": False}
    assert grounding_badge(not_grounded) == ("warning", "Not grounded")
    assert grounding_badge(_VALID_RESULT) == ("success", "Grounded")


# --- the real page (AppTest) against a faked HTTP backend ---

_APP_PATH = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")

# Invented text; the markup checks that it is shown as written, not interpreted.
_REASONING_CHUNKS = [
    "Invented thought one. ",
    "Source 1 looks <b>useful</b>.\n\n",
    "**Checked** [here](http://example.invalid) # done",
]
_REASONING = "".join(_REASONING_CHUNKS)


class _FakeBackend:
    def __init__(self) -> None:
        self.status: ModelStatus = _WARM_STATUS
        # One entry per expected ``POST /query/stream`` call, used in order.
        self.streams: list[httpx.Response] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/model/status":
            return httpx.Response(200, json=self.status)
        assert request.url.path == "/query/stream"
        return self.streams.pop(0)


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FakeBackend]:
    fake = _FakeBackend()
    transport = httpx.MockTransport(fake.handle)
    client_class, async_client_class = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: client_class(**{**kwargs, "transport": transport}),
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: async_client_class(**{**kwargs, "transport": transport}),
    )
    st.cache_data.clear()
    yield fake
    st.cache_data.clear()


def _frames(*events: tuple[str, dict[str, Any]]) -> bytes:
    return "".join(
        f"event: {event}\ndata: {json.dumps(data)}\n\n" for event, data in events
    ).encode()


def _sse_response(*events: tuple[str, dict[str, Any]]) -> httpx.Response:
    return httpx.Response(200, content=_frames(*events))


def _cut_response(
    failure: Exception, *events: tuple[str, dict[str, Any]]
) -> httpx.Response:
    """A stream that delivers ``events`` and then raises ``failure``."""

    def body() -> Iterator[bytes]:
        yield _frames(*events)
        raise failure

    return httpx.Response(200, content=body())


def _final(
    answer: str, *, grounded: bool = True, **debug: Any
) -> tuple[str, dict[str, Any]]:
    return "final", {
        "answer": answer,
        "citations": [],
        "confidence": 0.8,
        "grounded": grounded,
        "debug": {"route": "retrieval", **debug},
    }


def _answered_stream(answer: str, reasoning: list[str] | None = None) -> httpx.Response:
    return _sse_response(
        ("step_start", {"node": "generate"}),
        *[("reasoning", {"text": chunk}) for chunk in reasoning or []],
        ("token", {"text": "Streamed draft "}),
        ("token", {"text": "wording."}),
        ("step_end", {"node": "generate", "elapsed_ms": 1200}),
        _final(answer, grounding="ok"),
    )


def _open_page(*, model_warm: bool = True) -> AppTest:
    page = AppTest.from_file(_APP_PATH, default_timeout=60)
    page.session_state["model_warm"] = model_warm
    return page.run()


def _ask(page: AppTest) -> AppTest:
    page.text_area[0].input("What beam size does Gaze2Report use?")
    page.button[0].click()
    return page.run()


def _reasoning_boxes(page: AppTest) -> list[Any]:
    return [box for box in page.expander if box.label == "Reasoning"]


def _in_page_order(node: Node) -> Iterator[Node]:
    yield node
    if isinstance(node, Block):
        for index in sorted(node.children):
            yield from _in_page_order(node.children[index])


def _position(page: AppTest, element: Node) -> int:
    return next(
        i for i, node in enumerate(_in_page_order(page.main)) if node is element
    )


def _markdown_with(page: AppTest, text: str) -> list[Any]:
    return [element for element in page.markdown if text in element.value]


def test_page_shows_reasoning_collapsed_above_the_final_answer(
    backend: _FakeBackend,
) -> None:
    backend.streams = [
        _answered_stream("The beam width is three. [1]", _REASONING_CHUNKS)
    ]
    page = _ask(_open_page())

    assert not page.exception
    [box] = _reasoning_boxes(page)
    assert box.proto.expanded is False
    assert [element.value for element in box.text] == [_REASONING]
    assert all(not status.expander for status in page.status)
    [answer] = _markdown_with(page, "The beam width is three.")
    assert answer.value == "The beam width is three. [1]"
    assert _position(page, box) < _position(page, answer)
    # ``final`` is authoritative: the streamed draft is gone.
    assert not _markdown_with(page, "Streamed draft")
    # The reasoning is plain text only, never markdown or HTML.
    assert not _markdown_with(page, "Invented thought")


def test_page_fills_the_reasoning_box_while_the_answer_is_generated(
    backend: _FakeBackend,
) -> None:
    # An error the client does not handle stops the script mid-stream, which
    # leaves the page as it looks during generation.
    backend.streams = [
        _cut_response(
            RuntimeError("stop mid-stream"),
            ("step_start", {"node": "generate"}),
            *[("reasoning", {"text": chunk}) for chunk in _REASONING_CHUNKS],
            ("token", {"text": "Partial answer"}),
        )
    ]
    page = _ask(_open_page())

    # Only the planted error: no "expanders may not be nested" from Streamlit.
    assert [error.message for error in page.exception] == ["stop mid-stream"]
    [box] = _reasoning_boxes(page)
    assert box.proto.expanded is False
    assert [element.value for element in box.text] == [_REASONING]
    [status] = page.status
    assert not status.expander
    assert not [e for e in status.markdown if "Partial answer" in e.value]
    [partial] = _markdown_with(page, "Partial answer")
    assert _position(page, status) < _position(page, box) < _position(page, partial)


def test_page_without_reasoning_events_has_no_reasoning_box(
    backend: _FakeBackend,
) -> None:
    backend.streams = [_answered_stream("Plain answer. [1]")]
    page = _ask(_open_page())

    assert not page.exception
    assert _markdown_with(page, "Plain answer. [1]")
    assert not _reasoning_boxes(page)


def test_page_keeps_the_reasoning_after_a_rerun(backend: _FakeBackend) -> None:
    backend.streams = [_answered_stream("Answer. [1]", _REASONING_CHUNKS)]
    page = _ask(_open_page()).run()

    assert not page.exception
    [box] = _reasoning_boxes(page)
    assert [element.value for element in box.text] == [_REASONING]


def test_page_drops_the_old_reasoning_for_a_new_question(
    backend: _FakeBackend,
) -> None:
    backend.streams = [
        _answered_stream("First answer. [1]", _REASONING_CHUNKS),
        _answered_stream("Second answer. [1]"),
    ]
    page = _ask(_ask(_open_page()))

    assert not page.exception
    assert _markdown_with(page, "Second answer. [1]")
    assert not _reasoning_boxes(page)


@pytest.mark.parametrize(
    "failing_response",
    [
        lambda: httpx.Response(500),
        lambda: _cut_response(
            httpx.ReadError("connection lost"),
            ("reasoning", {"text": "Invented half thought"}),
            ("token", {"text": "Half an answer"}),
        ),
        lambda: _sse_response(("reasoning", {"text": "Invented half thought"})),
    ],
    ids=["http_error", "connection_lost", "no_final_event"],
)
def test_page_shows_no_reasoning_when_a_request_fails(
    backend: _FakeBackend, failing_response: Callable[[], httpx.Response]
) -> None:
    backend.streams = [
        _answered_stream("First answer. [1]", _REASONING_CHUNKS),
        failing_response(),
    ]
    page = _ask(_ask(_open_page()))

    assert not page.exception
    assert [e.value for e in page.error] == [
        "The backend returned an unexpected error. Check the server logs."
    ]
    assert page.session_state["reasoning"] == ""
    assert not _reasoning_boxes(page)
    assert not _markdown_with(page, "Half an answer")
    assert not _markdown_with(page, "First answer")


def test_page_shows_a_neutral_note_for_a_not_covered_answer(
    backend: _FakeBackend,
) -> None:
    sentence = "The provided papers do not cover this question."
    backend.streams = [
        _sse_response(_final(sentence, grounded=False, grounding="not_covered"))
    ]
    page = _ask(_open_page())

    assert not page.exception
    assert _NOT_COVERED_NOTE in [note.value for note in page.info]
    assert not page.warning
    assert not page.success
    assert _markdown_with(page, sentence)


@pytest.mark.parametrize("debug", [{"grounding": "no_markers"}, {}])
def test_page_keeps_the_warning_for_other_ungrounded_answers(
    backend: _FakeBackend, debug: dict[str, str]
) -> None:
    backend.streams = [_sse_response(_final("Unmarked.", grounded=False, **debug))]
    page = _ask(_open_page())

    assert not page.exception
    assert [warning.value for warning in page.warning] == ["Not grounded"]
    assert _NOT_COVERED_NOTE not in [note.value for note in page.info]


def test_page_shows_a_refusal_without_a_reasoning_box(
    backend: _FakeBackend,
) -> None:
    backend.streams = [
        _sse_response(
            _final(
                _REFUSAL_RESULT["answer"],
                grounded=False,
                route="unsafe_medical_advice",
                grounding="refused",
            )
        )
    ]
    page = _ask(_open_page())

    assert not page.exception
    assert "personal medical advice" in page.error[0].value
    assert not page.warning
    assert not _reasoning_boxes(page)


def test_page_loading_note_names_the_cold_answer_model(
    backend: _FakeBackend,
) -> None:
    backend.status = _two_model_status(warm=False, answer_model_warm=False)
    page = _open_page(model_warm=False)

    assert not page.exception
    assert [note.value for note in page.info] == [
        f"Model '{_ANSWER_MODEL}' is loading (~2 min)."
        " Chat will be available when ready."
    ]
    assert not page.text_area


def test_page_caption_shows_the_answer_model(backend: _FakeBackend) -> None:
    backend.status = _two_model_status(warm=True, answer_model_warm=True)
    page = _open_page()

    assert not page.exception
    assert [c.value for c in page.caption if _ANSWER_MODEL in c.value]
