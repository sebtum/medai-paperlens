from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import Request

from app.llm.factory import (
    DEFAULT_OLLAMA_ANSWER_MODEL,
    get_answer_llm_provider,
    get_llm_provider,
    make_answer_llm_provider,
    make_llm_provider,
)
from app.llm.gemini import GeminiClient
from app.llm.ollama import DEFAULT_OLLAMA_MODEL, OllamaClient

OCC_MODEL = "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"
REPO_ROOT = Path(__file__).parents[1]


@pytest.fixture
def ollama_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Default Ollama settings, whatever `.env` or the shell has set."""
    for name in (
        "LLM_PROVIDER",
        "OLLAMA_MODEL",
        "OLLAMA_ANSWER_MODEL",
        "OLLAMA_THINK",
        "OLLAMA_NUM_CTX",
        "OLLAMA_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


async def _sent_payload(client: object) -> dict:
    """The body `client.generate` would post."""
    assert isinstance(client, OllamaClient)
    mock_http = AsyncMock()
    mock_response = MagicMock()
    mock_response.json.return_value = {"response": "ok"}
    mock_http.post.return_value = mock_response
    client._http = mock_http
    await client.generate("hello")
    _, kwargs = mock_http.post.call_args
    return kwargs["json"]


def test_default_provider_is_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    provider = make_llm_provider()
    assert isinstance(provider, OllamaClient)


def test_gemini_provider_without_api_key_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        make_llm_provider()


def test_gemini_provider_with_api_key_returns_gemini_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    provider = make_llm_provider()
    assert isinstance(provider, GeminiClient)


def test_gemini_model_default_is_flash_lite(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    provider = make_llm_provider()
    assert isinstance(provider, GeminiClient)
    assert provider.model == "gemini-3.5-flash-lite"


def test_gemini_model_env_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    provider = make_llm_provider()
    assert isinstance(provider, GeminiClient)
    assert provider.model == "gemini-3.8-flash"


def test_unknown_provider_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        make_llm_provider()


async def test_think_false_lands_at_payload_top_level_not_options() -> None:
    """Regression guard: `think` must be a top-level Ollama payload field, not
    nested inside `options` - that was the latency bug the think plumbing fix
    addresses (see plan_llm_model_decision.md).
    """
    client = OllamaClient("http://localhost:11434", "qwen3:0.6b", think=False)
    mock_http = AsyncMock()
    mock_response = MagicMock()
    mock_response.json.return_value = {"response": "ok"}
    mock_http.post.return_value = mock_response
    client._http = mock_http

    await client.generate("hello")

    _, kwargs = mock_http.post.call_args
    payload = kwargs["json"]
    assert payload["think"] is False
    assert "think" not in payload["options"]


async def test_default_answer_model_is_a_second_occ_client(
    ollama_env: pytest.MonkeyPatch,
) -> None:
    """S3.1: the two steps use different models by default."""
    llm = make_llm_provider()
    answer_llm = make_answer_llm_provider(llm)

    assert answer_llm is not llm
    assert llm.model == "qwen3:0.6b"
    assert answer_llm.model == OCC_MODEL

    rewrite = await _sent_payload(llm)
    assert rewrite["model"] == "qwen3:0.6b"
    assert rewrite["think"] is False
    assert "num_predict" not in rewrite["options"]

    answer = await _sent_payload(answer_llm)
    assert answer["model"] == OCC_MODEL
    assert answer["options"] == {"num_ctx": 8192, "num_predict": 1536}
    assert "think" not in answer


def test_empty_answer_model_means_the_default(
    ollama_env: pytest.MonkeyPatch,
) -> None:
    ollama_env.setenv("OLLAMA_ANSWER_MODEL", "")
    assert make_answer_llm_provider(make_llm_provider()).model == OCC_MODEL


@pytest.mark.parametrize("name", ["qwen3:0.6b", "qwen3:1.7b"])
async def test_equal_names_give_one_client(
    ollama_env: pytest.MonkeyPatch, name: str
) -> None:
    """S3.2: equal names mean one model."""
    ollama_env.setenv("OLLAMA_MODEL", name)
    ollama_env.setenv("OLLAMA_ANSWER_MODEL", name)
    llm = make_llm_provider()

    assert make_answer_llm_provider(llm) is llm
    payload = await _sent_payload(llm)
    assert payload["model"] == name
    assert payload["think"] is False
    assert "num_predict" not in payload["options"]


async def test_one_occ_model_for_both_steps_keeps_the_occ_settings(
    ollama_env: pytest.MonkeyPatch,
) -> None:
    ollama_env.setenv("OLLAMA_MODEL", OCC_MODEL)
    llm = make_llm_provider()

    assert make_answer_llm_provider(llm) is llm
    payload = await _sent_payload(llm)
    assert payload["options"]["num_predict"] == 1536
    assert "think" not in payload


async def test_other_answer_model_is_set_up_like_the_rewrite_client(
    ollama_env: pytest.MonkeyPatch,
) -> None:
    ollama_env.setenv("OLLAMA_ANSWER_MODEL", "qwen3:1.7b")
    ollama_env.setenv("OLLAMA_THINK", "true")
    ollama_env.setenv("OLLAMA_NUM_CTX", "4096")
    llm = make_llm_provider()
    answer_llm = make_answer_llm_provider(llm)

    assert answer_llm is not llm
    rewrite = await _sent_payload(llm)
    answer = await _sent_payload(answer_llm)
    assert answer["model"] == "qwen3:1.7b"
    for payload in (rewrite, answer):
        assert payload["think"] is True
        assert payload["options"] == {"num_ctx": 4096}


def test_gemini_ignores_the_answer_model(ollama_env: pytest.MonkeyPatch) -> None:
    ollama_env.setenv("LLM_PROVIDER", "gemini")
    ollama_env.setenv("GEMINI_API_KEY", "test-key")
    ollama_env.setenv("OLLAMA_ANSWER_MODEL", OCC_MODEL)
    llm = make_llm_provider()

    assert make_answer_llm_provider(llm) is llm


def test_dependencies_read_their_own_app_state() -> None:
    state = SimpleNamespace(llm=object(), answer_llm=object())
    request = cast(Request, SimpleNamespace(app=SimpleNamespace(state=state)))

    assert get_llm_provider(request) is state.llm
    assert get_answer_llm_provider(request) is state.answer_llm


def _compose_service(name: str) -> str:
    """The text of one service block in docker-compose.yml."""
    text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    lines: list[str] = []
    for line in text.split(f"\n  {name}:\n", 1)[1].splitlines():
        if line and not line.startswith("    "):
            break
        lines.append(line)
    return "\n".join(lines)


@pytest.mark.parametrize("service", ["ollama", "api"])
def test_compose_passes_both_model_names_with_the_app_defaults(service: str) -> None:
    block = _compose_service(service)

    assert DEFAULT_OLLAMA_ANSWER_MODEL == OCC_MODEL
    assert f"OLLAMA_MODEL: ${{OLLAMA_MODEL:-{DEFAULT_OLLAMA_MODEL}}}" in block
    assert f"OLLAMA_ANSWER_MODEL: ${{OLLAMA_ANSWER_MODEL:-{OCC_MODEL}}}" in block


def test_compose_ollama_is_healthy_only_with_both_models() -> None:
    block = _compose_service("ollama")
    check = next(line for line in block.splitlines() if "test:" in line)

    assert r"ollama show \"$$OLLAMA_MODEL\"" in check
    assert r"ollama show \"$$OLLAMA_ANSWER_MODEL\"" in check
    assert "&&" in check
    assert "start_period: 60m" in block  # a slow first download is not "unhealthy"
    assert "LLAMA_ARG_CACHE_RAM: ${LLAMA_ARG_CACHE_RAM:-0}" in block


def test_start_script_and_env_example_name_the_same_defaults() -> None:
    script = (REPO_ROOT / "scripts" / "start_ollama.sh").read_bytes()
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")

    assert b"\r\n" not in script  # the container's sh needs LF line endings
    assert f"${{OLLAMA_MODEL:-{DEFAULT_OLLAMA_MODEL}}}".encode() in script
    assert f"${{OLLAMA_ANSWER_MODEL:-{OCC_MODEL}}}".encode() in script
    assert f"\nOLLAMA_ANSWER_MODEL={OCC_MODEL}\n" in env_example
