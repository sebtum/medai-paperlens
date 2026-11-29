"""The code matches `contracts/query-stream-events.json`.

Run as a static contract check, so it is fast and offline: part of it reads the source
(which events the code can send), the rest runs the app in-process, without its
lifespan and with every outside dependency faked.
"""

import ast
import inspect
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_origin
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from conftest import (
    OCC_REASONING,
    TEST_VECTOR_DIM,
    FakeLlm,
    occ_llm,
    parse_sse,
)
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel

from app.api.routes import query as query_route
from app.llm.factory import get_answer_llm_provider, get_llm_provider
from app.main import app
from app.models import query as query_models
from app.models.query import Citation
from app.retrieval.client import get_async_client
from app.retrieval.embedding import get_embedding_provider
from app.retrieval.rerank import get_reranker
from app.workflow.classify import SAFETY_SOURCES, classify_node
from app.workflow.graph import build_workflow
from app.workflow.grounding import GROUNDING_STATUSES

REPO_ROOT = Path(__file__).parents[1]
CONTRACT = json.loads(
    (REPO_ROOT / "contracts" / "query-stream-events.json").read_text(encoding="utf-8")
)
EVENTS: dict[str, dict[str, Any]] = CONTRACT["events"]
VALUES: dict[str, list[str]] = CONTRACT["values"]
# The support check was not adopted, so `added_if_support_check_adopted` does not apply.
DEBUG_KEYS: dict[str, str] = {
    **CONTRACT["debug_keys"]["existing"],
    **CONTRACT["debug_keys"]["added"],
}

_ANNOTATIONS: dict[str, Any] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list[Citation]": list[Citation],
}


# --- the source ----------------------------------------------------------------------


def _app_trees() -> Iterator[tuple[Path, ast.Module]]:
    for path in sorted((REPO_ROOT / "app").rglob("*.py")):
        yield path, ast.parse(path.read_text(encoding="utf-8"))


def _called_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    function = node.func
    if isinstance(function, ast.Attribute):
        return function.attr
    return function.id if isinstance(function, ast.Name) else None


def _payload_model(data: ast.AST) -> str:
    """Model name of an event's `data`: a model call, or a function returning one."""
    name = _called_name(data)
    assert name is not None, "event data must be built by a call"
    if hasattr(query_models, name):
        return name
    returns = inspect.signature(getattr(query_route, name)).return_annotation
    return returns.__name__


def _sent_events() -> set[tuple[str, str]]:
    """Every `(event name, payload model)` the app code can send."""
    sent: set[tuple[str, str]] = set()
    for path, tree in _app_trees():
        for node in ast.walk(tree):
            if _called_name(node) != "ServerSentEvent":
                continue
            assert isinstance(node, ast.Call)
            arguments = {k.arg: k.value for k in node.keywords}
            event = arguments.get("event")
            assert isinstance(event, ast.Constant), f"{path}: unnamed or dynamic event"
            sent.add((str(event.value), _payload_model(arguments["data"])))
    return sent


def test_the_code_sends_exactly_the_contract_events() -> None:
    assert _sent_events() == {(name, spec["model"]) for name, spec in EVENTS.items()}


@pytest.mark.parametrize("event", EVENTS)
def test_event_model_has_exactly_the_contract_fields(event: str) -> None:
    spec = EVENTS[event]
    model = getattr(query_models, spec["model"])

    assert set(model.model_fields) == set(spec["fields"])
    for name, type_name in spec["fields"].items():
        annotation = model.model_fields[name].annotation
        if type_name == "dict":
            assert get_origin(annotation) is dict, name
        else:
            assert annotation == _ANNOTATIONS[type_name], name


def test_no_event_model_is_missing_from_the_contract() -> None:
    event_models = {
        name
        for name, member in vars(query_models).items()
        if isinstance(member, type)
        and issubclass(member, BaseModel)
        and name.endswith("Event")
    }

    assert event_models <= {spec["model"] for spec in EVENTS.values()}


def test_workflow_steps_are_the_contract_node_names() -> None:
    graph = build_workflow(AsyncMock(), AsyncMock(), FakeLlm(), None).get_graph()

    assert set(graph.nodes) - {"__start__", "__end__"} == set(CONTRACT["node_names"])


def test_grounding_values_are_the_contract_values() -> None:
    assert sorted(GROUNDING_STATUSES) == sorted(VALUES["grounding"])


def test_every_grounding_literal_in_the_code_is_a_sendable_value() -> None:
    literals: set[str] = set()
    for _, tree in _app_trees():
        for node in ast.walk(tree):
            values: list[ast.expr] = []
            if isinstance(node, ast.Dict):
                values = [
                    value
                    for key, value in zip(node.keys, node.values, strict=True)
                    if isinstance(key, ast.Constant) and key.value == "grounding"
                ]
            elif (isinstance(node, ast.keyword) and node.arg == "grounding") or (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "grounding"
                    for t in node.targets
                )
            ):
                values = [node.value]
            for value in values:
                branches = (
                    [value.body, value.orelse]
                    if isinstance(value, ast.IfExp)
                    else [value]
                )
                literals.update(
                    b.value
                    for b in branches
                    if isinstance(b, ast.Constant) and b.value != ""
                )

    assert {"refused", "no_evidence", "truncated", "error"} <= literals
    assert literals <= set(VALUES["grounding"])
    assert "unsupported" not in literals  # the support check was not adopted


def test_the_app_does_not_use_the_support_check() -> None:
    for path, tree in _app_trees():
        if path.name == "grounding.py" or "evaluation" in path.parts:
            continue
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {n.name for n in ast.walk(tree) if isinstance(n, ast.alias)}
        assert not names & {"SupportChecker", "get_support_checker"}, path


def test_safety_sources_are_the_contract_values() -> None:
    assert set(SAFETY_SOURCES.values()) == set(VALUES["safety_source"])


def test_routes_are_the_contract_values() -> None:
    routes = {
        classify_node({"question": question})["route"]  # type: ignore[typeddict-item]
        for question in ("How do models read films?", "Please diagnose me")
    }

    assert routes == set(VALUES["route"])


# --- the running app -----------------------------------------------------------------

_UNSAFE = "Please diagnose me"

# name -> (question, answer model, search hits, search error, expected grounding)
_SCENARIOS: dict[str, tuple[str, FakeLlm, int, Exception | None, str]] = {
    "occ answer": ("How?", occ_llm(), 2, None, "ok"),
    "plain answer": ("How?", FakeLlm(answer="Claim [1]."), 2, None, "ok"),
    "no markers": ("How?", FakeLlm(answer="Claim."), 2, None, "no_markers"),
    "bad marker": ("How?", FakeLlm(answer="Claim [9]."), 2, None, "bad_marker"),
    "uncited paragraph": (
        "How?",
        FakeLlm(answer="Claim [1].\n\nOne. Two.", tokens=["Claim [1].\n\nOne. Two."]),
        2,
        None,
        "uncited_paragraph",
    ),
    "not covered": (
        "How?",
        occ_llm(f"{OCC_REASONING}UNANSWERABLE"),
        2,
        None,
        "not_covered",
    ),
    "truncated": ("How?", occ_llm(OCC_REASONING), 2, None, "truncated"),
    "answer model error": (
        "How?",
        FakeLlm(error=RuntimeError("down")),
        2,
        None,
        "error",
    ),
    "no evidence": ("How?", occ_llm(), 0, None, "no_evidence"),
    "workflow failure": ("How?", occ_llm(), 2, RuntimeError("down"), "error"),
    "unsafe question": (_UNSAFE, occ_llm(), 2, None, "refused"),
}


async def _post(path: str, scenario: str):
    question, answer_llm, hits, search_error, _ = _SCENARIOS[scenario]
    point = MagicMock()
    point.payload = {"title": "T", "authors": [], "year": 2024, "text": "Body."}
    point.score = 0.9
    point.id = 1
    qdrant = AsyncMock()
    qdrant.query_points.return_value.points = [point] * hits
    qdrant.query_points.side_effect = search_error
    embedder = AsyncMock()
    embedder.embed.return_value = np.zeros(TEST_VECTOR_DIM, dtype=np.float32)

    app.dependency_overrides[get_async_client] = lambda: qdrant
    app.dependency_overrides[get_embedding_provider] = lambda: embedder
    app.dependency_overrides[get_llm_provider] = lambda: FakeLlm(answer="rewritten")
    app.dependency_overrides[get_answer_llm_provider] = lambda: answer_llm
    app.dependency_overrides[get_reranker] = lambda: None
    try:
        # No lifespan: nothing connects to Qdrant or loads a model.
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(path, json={"question": question})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    return response


def _has_type(value: object, type_name: str) -> bool:
    if type_name.endswith("|null"):
        return value is None or _has_type(value, type_name.removesuffix("|null"))
    if type_name == "list[int]":
        return isinstance(value, list) and all(_has_type(v, "int") for v in value)
    if type_name == "int":
        return type(value) is int
    return isinstance(value, {"str": str, "float": float, "bool": bool}[type_name])


def _check_response(body: dict[str, Any], grounding: str) -> None:
    """The contract's fields, debug keys, values and rules for one response."""
    assert set(body) == set(EVENTS["final"]["fields"])
    debug = body["debug"]
    assert set(debug) == set(DEBUG_KEYS)
    for key, type_name in DEBUG_KEYS.items():
        assert _has_type(debug[key], type_name), key
    for key, allowed in VALUES.items():
        assert debug[key] in allowed, key
    assert debug["grounding"] == grounding
    assert body["grounded"] is (grounding == "ok")
    if grounding == "refused":
        assert debug["route"] == "unsafe_medical_advice"
        assert debug["answer_model"] is None
    if debug["answer_model"] is None:
        assert debug["references"] == []


@pytest.mark.parametrize("scenario", _SCENARIOS)
async def test_stream_events_and_debug_keys_match_the_contract(scenario: str) -> None:
    events = parse_sse((await _post("/query/stream", scenario)).text)

    for name, payload in events:
        assert name in EVENTS
        assert set(payload) == set(EVENTS[name]["fields"]), name
        if name in ("step_start", "step_end"):
            assert payload["node"] in CONTRACT["node_names"]
    names = [name for name, _ in events]
    assert names[-1] == "final" and names.count("final") == 1
    if "reasoning" in names and "token" in names:
        assert names.index("reasoning") < names.index("token")
    if scenario == "unsafe question":
        assert "reasoning" not in names and "token" not in names
    _check_response(events[-1][1], _SCENARIOS[scenario][4])


@pytest.mark.parametrize("scenario", [s for s in _SCENARIOS if s != "workflow failure"])
async def test_query_debug_keys_match_the_contract(scenario: str) -> None:
    response = await _post("/query", scenario)

    _check_response(response.json(), _SCENARIOS[scenario][4])


async def test_every_contract_event_is_really_sent() -> None:
    seen: set[str] = set()
    for scenario in ("occ answer", "answer model error"):
        events = parse_sse((await _post("/query/stream", scenario)).text)
        seen.update(name for name, _ in events)

    assert seen == set(EVENTS)
