import json

import httpx
import pytest

from app.llm.gemini import GeminiClient
from app.llm.ollama import OllamaClient, make_ollama_client


def _ndjson(*chunks: dict) -> bytes:
    return ("\n".join(json.dumps(c) for c in chunks) + "\n").encode()


def _client(handler) -> OllamaClient:
    client = OllamaClient("http://ollama", "qwen3:0.6b", think=False)
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


async def test_ollama_stream_generate_yields_response_chunks():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_ndjson(
                {"response": "Hel", "done": False},
                {"response": "lo", "done": False},
                {"response": "", "done": True},
            ),
        )

    client = _client(handler)
    tokens = [t async for t in client.stream("hi", temperature=0.1)]

    assert tokens == ["Hel", "lo"]
    assert seen["url"] == "http://ollama/api/generate"
    assert seen["payload"]["stream"] is True
    assert seen["payload"]["prompt"] == "hi"
    assert seen["payload"]["options"] == {"temperature": 0.1}
    assert seen["payload"]["think"] is False


async def test_ollama_stream_chat_yields_message_content():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(
            200,
            content=_ndjson(
                {"message": {"role": "assistant", "content": "A"}},
                {"message": {"role": "assistant", "content": "B"}},
                {"message": {"role": "assistant", "content": ""}, "done": True},
            ),
        )

    client = _client(handler)
    tokens = [t async for t in client.stream([{"role": "user", "content": "q"}])]

    assert tokens == ["A", "B"]
    assert seen["url"] == "http://ollama/api/chat"


async def test_ollama_stream_never_yields_thinking():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_ndjson(
                {"response": "", "thinking": "hmm"},
                {"response": "answer"},
                {"message": {"content": "", "thinking": "x"}},
            ),
        )

    client = _client(handler)
    assert [t async for t in client.stream("hi")] == ["answer"]


async def test_ollama_stream_http_error_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=b"boom")

    client = _client(handler)
    with pytest.raises(httpx.HTTPStatusError):
        _ = [t async for t in client.stream("hi")]


async def test_ollama_stream_requires_context_manager():
    client = OllamaClient("http://ollama", "m")
    with pytest.raises(RuntimeError):
        _ = [t async for t in client.stream("hi")]


def _num_ctx_client(handler, num_ctx: int | None = 8192) -> OllamaClient:
    client = OllamaClient("http://ollama", "qwen3:0.6b", think=False, num_ctx=num_ctx)
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


async def test_ollama_num_ctx_is_sent_on_stream_and_generate():
    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        if payloads[-1]["stream"]:
            return httpx.Response(200, content=_ndjson({"response": "x"}))
        return httpx.Response(200, json={"response": "x"})

    client = _num_ctx_client(handler)
    _ = [t async for t in client.stream("hi", temperature=0.1)]
    await client.generate("hi")

    assert payloads[0]["options"] == {"num_ctx": 8192, "temperature": 0.1}
    assert payloads[1]["options"] == {"num_ctx": 8192}


async def test_ollama_explicit_kwarg_overrides_num_ctx():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"response": "x"})

    await _num_ctx_client(handler).generate("hi", num_ctx=2048)

    assert seen["payload"]["options"] == {"num_ctx": 2048}


async def test_ollama_warmup_sends_the_same_num_ctx():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={})

    await _num_ctx_client(handler, num_ctx=4096).warmup()

    assert seen["url"] == "http://ollama/api/generate"
    assert seen["payload"]["options"] == {"num_ctx": 4096}
    assert seen["payload"]["keep_alive"] == -1


async def test_ollama_without_num_ctx_sends_no_num_ctx():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"response": "x"})

    await _num_ctx_client(handler, num_ctx=None).generate("hi")

    assert "num_ctx" not in seen["payload"]["options"]


OCC_MODEL = "hf.co/occ-ai/OCC-RAG-0.6B-GGUF:Q4_K_M"


def _made_client(monkeypatch, model: str | None, handler) -> OllamaClient:
    """A client from `make_ollama_client`, answering through `handler`."""
    for name in ("OLLAMA_MODEL", "OLLAMA_NUM_CTX", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OLLAMA_THINK", "true")
    client = make_ollama_client(model)
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def _recording_handler(payloads: list[dict]):
    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        if payloads[-1]["stream"]:
            return httpx.Response(200, content=_ndjson({"response": "x"}))
        return httpx.Response(200, json={"response": "x"})

    return handler


async def test_occ_client_sends_the_output_cap_and_no_think(monkeypatch):
    payloads: list[dict] = []
    client = _made_client(monkeypatch, OCC_MODEL, _recording_handler(payloads))

    assert [t async for t in client.stream("hi")] == ["x"]
    await client.generate("hi")

    assert len(payloads) == 2
    for payload in payloads:
        assert payload["model"] == OCC_MODEL
        assert payload["prompt"] == "hi"
        assert payload["options"] == {"num_ctx": 8192, "num_predict": 1536}
        assert "think" not in payload


async def test_occ_warmup_loads_with_num_ctx_only(monkeypatch):
    payloads: list[dict] = []
    client = _made_client(monkeypatch, OCC_MODEL, _recording_handler(payloads))

    await client.warmup()

    assert payloads[0]["options"] == {"num_ctx": 8192}
    assert payloads[0]["keep_alive"] == -1
    assert "think" not in payloads[0]


async def test_explicit_kwarg_overrides_the_output_cap(monkeypatch):
    payloads: list[dict] = []
    client = _made_client(monkeypatch, OCC_MODEL, _recording_handler(payloads))

    await client.generate("hi", num_predict=10)

    assert payloads[0]["options"] == {"num_ctx": 8192, "num_predict": 10}


async def test_non_occ_client_sends_think_and_no_output_cap(monkeypatch):
    payloads: list[dict] = []
    client = _made_client(monkeypatch, None, _recording_handler(payloads))

    _ = [t async for t in client.stream("hi")]

    assert payloads[0]["model"] == "qwen3:0.6b"
    assert payloads[0]["think"] is True
    assert payloads[0]["options"] == {"num_ctx": 8192}


@pytest.mark.parametrize(
    ("loaded", "warm"),
    [([OCC_MODEL], True), (["qwen3:0.6b"], False), ([], False)],
)
async def test_is_model_warm_matches_the_hf_model_name(monkeypatch, loaded, warm):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": n} for n in loaded]})

    client = _made_client(monkeypatch, OCC_MODEL, handler)

    assert await client.is_model_warm() is warm


def test_make_ollama_client_reads_num_ctx(monkeypatch):
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    assert make_ollama_client()._num_ctx == 8192
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")
    assert make_ollama_client()._num_ctx == 16384
    monkeypatch.setenv("OLLAMA_NUM_CTX", "")
    assert make_ollama_client()._num_ctx == 8192


class _FakeChunk:
    def __init__(self, text: str | None) -> None:
        self.text = text


class _FakeGeminiModels:
    def __init__(self, texts: list[str | None]) -> None:
        self._texts = texts
        self.calls: list[dict] = []

    async def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)

        async def gen():
            for t in self._texts:
                yield _FakeChunk(t)

        return gen()


class _FakeGenaiClient:
    def __init__(self, models: _FakeGeminiModels) -> None:
        self.aio = type("Aio", (), {"models": models})()


async def test_gemini_stream_yields_chunk_texts_and_skips_empty():
    models = _FakeGeminiModels(["Hel", None, "", "lo"])
    client = GeminiClient("gemini-test", api_key="k")
    client._client = _FakeGenaiClient(models)

    tokens = [t async for t in client.stream([{"role": "user", "content": "q"}])]

    assert tokens == ["Hel", "lo"]
    assert models.calls == [{"model": "gemini-test", "contents": "q", "config": None}]


async def test_gemini_stream_requires_context_manager():
    client = GeminiClient("gemini-test", api_key="k")
    with pytest.raises(RuntimeError):
        _ = [t async for t in client.stream("hi")]


def test_fake_llm_satisfies_llm_provider():
    from conftest import FakeLlm

    from app.llm.base import LlmProvider

    assert isinstance(FakeLlm(), LlmProvider)


async def test_no_langsmith_client_is_built_when_tracing_unset(monkeypatch):
    import langsmith

    def _boom(*args, **kwargs):
        raise AssertionError("langsmith.Client constructed while tracing is off")

    monkeypatch.setattr(langsmith.Client, "__init__", _boom)

    def handler(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["stream"]:
            return httpx.Response(200, content=_ndjson({"response": "ok"}))
        return httpx.Response(200, json={"response": "ok"})

    client = _client(handler)
    assert await client.generate("hi") == "ok"
    assert [t async for t in client.stream("hi")] == ["ok"]

    gemini = GeminiClient("gemini-test", api_key="k")
    gemini._client = _FakeGenaiClient(_FakeGeminiModels(["a", "b"]))
    assert [t async for t in gemini.stream("hi")] == ["a", "b"]
