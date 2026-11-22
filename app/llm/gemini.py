"""Opt-in Gemini provider (ADR-0007 extension, ADR-0016).

Ollama remains the required default; this provider is only constructed when
LLM_PROVIDER=gemini is set explicitly (see app/llm/factory.py). The
google-genai package is an optional extra (see pyproject.toml `gemini`
extra) and is only imported lazily, so this module loads fine even when it
isn't installed.
"""

import os
from collections.abc import AsyncIterator, Mapping, Sequence
from types import TracebackType
from typing import Any

from langsmith import traceable
from pydantic import ValidationError

from app.llm.base import T, join_chunks

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class StructuredOutputError(ValueError):
    """The model's reply was not valid JSON for the requested response model."""


class GeminiClient:
    """Thin adapter over the google-genai SDK, structurally matching LlmProvider."""

    def __init__(self, model: str, api_key: str | None = None) -> None:
        self._model = model
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self._client: Any = None

    @property
    def model(self) -> str:
        return self._model

    async def __aenter__(self) -> GeminiClient:
        from google import genai  # optional dep, imported lazily

        self._client = genai.Client(api_key=self._api_key)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._client = None

    @traceable(run_type="llm", name="gemini.generate")
    async def generate(
        self,
        prompt: str | Sequence[Mapping[str, str]],
        **kwargs: Any,
    ) -> str:
        if self._client is None:
            raise RuntimeError("GeminiClient must be used as async context manager")
        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=self._contents(prompt),
            config=self._config(kwargs.get("temperature")),
        )
        return str(response.text)

    @traceable(run_type="llm", name="gemini.stream", reduce_fn=join_chunks)
    async def stream(
        self,
        prompt: str | Sequence[Mapping[str, str]],
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Yield non-empty text chunks from the SDK's streaming call."""
        if self._client is None:
            raise RuntimeError("GeminiClient must be used as async context manager")
        chunks = await self._client.aio.models.generate_content_stream(
            model=self._model,
            contents=self._contents(prompt),
            config=self._config(kwargs.get("temperature")),
        )
        async for chunk in chunks:
            if chunk.text:
                yield str(chunk.text)

    @staticmethod
    def _contents(prompt: str | Sequence[Mapping[str, str]]) -> str:
        if isinstance(prompt, str):
            return prompt
        return "\n\n".join(m["content"] for m in prompt)

    @staticmethod
    def _config(temperature: float | None, **extra: Any) -> dict[str, Any] | None:
        """SDK generation config as a plain dict; None when nothing is set."""
        config = dict(extra)
        if temperature is not None:
            config["temperature"] = temperature
        return config or None

    @traceable(run_type="llm", name="gemini.generate_structured")
    async def generate_structured(
        self,
        prompt: str | Sequence[Mapping[str, str]],
        response_model: type[T],
        *,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> T:
        """One call that must return JSON matching `response_model`.

        Sends the model's JSON schema with `response_mime_type="application/json"`
        and validates the reply. Invalid or empty JSON raises StructuredOutputError.
        """
        if self._client is None:
            raise RuntimeError("GeminiClient must be used as async context manager")
        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=self._contents(prompt),
            config=self._config(
                temperature,
                response_mime_type="application/json",
                response_json_schema=response_model.model_json_schema(),
            ),
        )
        text = response.text
        if not text:
            raise StructuredOutputError(
                f"{self._model} returned no text for {response_model.__name__}"
            )
        try:
            return response_model.model_validate_json(text)
        except ValidationError as exc:
            raise StructuredOutputError(
                f"{self._model} returned invalid JSON for "
                f"{response_model.__name__}: {exc.error_count()} validation error(s)"
            ) from exc

    async def warmup(self) -> None:
        """No-op: Gemini is a hosted API with no local model to warm."""
        return None

    async def is_model_warm(self) -> bool:
        """Always True: there is no cold-start concept for a hosted API."""
        return True
