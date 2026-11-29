import os
from typing import cast

from fastapi import Request

from app.llm.base import LlmProvider
from app.llm.gemini import DEFAULT_GEMINI_MODEL, GeminiClient
from app.llm.ollama import OllamaClient, make_ollama_client

DEFAULT_OLLAMA_ANSWER_MODEL = "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"


def make_gemini_client() -> GeminiClient:
    model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    return GeminiClient(model)


def make_llm_provider() -> OllamaClient | GeminiClient:
    provider = os.environ.get("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "ollama":
        return make_ollama_client()
    if provider == "gemini":
        return make_gemini_client()
    raise ValueError(
        f"Unknown LLM_PROVIDER {provider!r}, expected 'ollama' or 'gemini'"
    )


def make_answer_llm_provider(
    llm: OllamaClient | GeminiClient,
) -> OllamaClient | GeminiClient:
    """The provider of the answer (generate) step, next to `llm` for the rewrite step.

    Ollama: `OLLAMA_ANSWER_MODEL` (unset or empty: OCC-RAG-0.6B). Returns `llm`
    itself when both steps use the same model name, and always for Gemini, which
    ignores the setting.
    """
    if isinstance(llm, GeminiClient):
        return llm
    model = os.environ.get("OLLAMA_ANSWER_MODEL") or DEFAULT_OLLAMA_ANSWER_MODEL
    return llm if model == llm.model else make_ollama_client(model)


def get_llm_provider(request: Request) -> LlmProvider:
    return cast(LlmProvider, request.app.state.llm)


def get_answer_llm_provider(request: Request) -> LlmProvider:
    return cast(LlmProvider, request.app.state.answer_llm)
