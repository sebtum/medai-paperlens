"""GeminiClient tests with a fake SDK client: no network, no google-genai import."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, Field

from app.llm.gemini import DEFAULT_GEMINI_MODEL, GeminiClient, StructuredOutputError


class _Verdict(BaseModel):
    ok: bool
    reason: str = Field(max_length=50)


class _FakeModels:
    def __init__(self, text: str | None = "hello", chunks: list[str] | None = None):
        self.text = text
        self.chunks = chunks or []
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text)

    async def generate_content_stream(
        self, **kwargs: Any
    ) -> AsyncIterator[SimpleNamespace]:
        self.calls.append(kwargs)

        async def _iterate() -> AsyncIterator[SimpleNamespace]:
            for chunk in self.chunks:
                yield SimpleNamespace(text=chunk)

        return _iterate()


def _client(models: _FakeModels) -> GeminiClient:
    client = GeminiClient("gemini-test", api_key="test-key")
    client._client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return client


def test_default_model_is_flash_lite() -> None:
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"


async def test_generate_without_temperature_sends_no_config() -> None:
    models = _FakeModels(text="hi")
    assert await _client(models).generate("question") == "hi"
    assert models.calls[0]["model"] == "gemini-test"
    assert models.calls[0]["contents"] == "question"
    assert models.calls[0]["config"] is None


async def test_generate_passes_temperature_through() -> None:
    models = _FakeModels()
    await _client(models).generate("q", temperature=0.0)
    assert models.calls[0]["config"] == {"temperature": 0.0}


async def test_stream_passes_temperature_and_skips_empty_chunks() -> None:
    models = _FakeModels(chunks=["a", "", "b"])
    parts = [p async for p in _client(models).stream("q", temperature=0.2)]
    assert parts == ["a", "b"]
    assert models.calls[0]["config"] == {"temperature": 0.2}


async def test_generate_structured_sends_json_mime_and_schema() -> None:
    models = _FakeModels(text='{"ok": true, "reason": "fine"}')
    result = await _client(models).generate_structured(
        "judge this", _Verdict, temperature=0.0
    )
    assert result == _Verdict(ok=True, reason="fine")
    config = models.calls[0]["config"]
    assert config["response_mime_type"] == "application/json"
    assert config["response_json_schema"] == _Verdict.model_json_schema()
    assert config["temperature"] == 0.0


async def test_generate_structured_without_temperature_omits_it() -> None:
    models = _FakeModels(text='{"ok": false, "reason": "no"}')
    await _client(models).generate_structured("p", _Verdict)
    assert "temperature" not in models.calls[0]["config"]


@pytest.mark.parametrize(
    "text",
    ["not json", '{"ok": "maybe", "reason": "x"}', '{"ok": true}', "", None],
)
async def test_generate_structured_invalid_reply_raises_clear_error(
    text: str | None,
) -> None:
    client = _client(_FakeModels(text=text))
    with pytest.raises(StructuredOutputError, match="_Verdict"):
        await client.generate_structured("p", _Verdict)


async def test_generate_structured_requires_context_manager() -> None:
    client = GeminiClient("gemini-test", api_key="test-key")
    with pytest.raises(RuntimeError, match="context manager"):
        await client.generate_structured("p", _Verdict)
