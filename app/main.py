import asyncio
import logging
from contextlib import AsyncExitStack, asynccontextmanager

import dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes.health import router as health_router
from app.api.routes.model import router as model_router
from app.api.routes.query import router as query_router
from app.core.exceptions import UnsafeQueryError
from app.llm.factory import make_answer_llm_provider, make_llm_provider
from app.retrieval.client import get_async_client
from app.retrieval.consistency import embedding_model_mismatch
from app.retrieval.embedding import get_model_name

dotenv.load_dotenv()
logging.getLogger("app").setLevel(logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    mismatch = await embedding_model_mismatch(get_async_client(), get_model_name())
    if mismatch:
        logger.warning("Embedding model mismatch: %s", mismatch)
    async with AsyncExitStack() as clients:
        llm = make_llm_provider()
        answer_llm = make_answer_llm_provider(llm)
        # One model for both steps is one object: open and warm it only once.
        providers = [llm] if answer_llm is llm else [llm, answer_llm]
        for provider in providers:
            await clients.enter_async_context(provider)
        app.state.llm = llm
        app.state.answer_llm = answer_llm
        app.state.warmup_task = asyncio.gather(*(p.warmup() for p in providers))
        yield


app = FastAPI(title="MedAI PaperLens", version="0.1.0", lifespan=lifespan)

app.include_router(health_router)
app.include_router(model_router, prefix="/model")
app.include_router(query_router)


@app.exception_handler(UnsafeQueryError)
async def unsafe_query_handler(request: Request, exc: UnsafeQueryError) -> JSONResponse:
    return JSONResponse(
        status_code=200,
        content={
            "answer": "Literature summaries only — no medical advice.",
            "citations": [],
            "confidence": 0.0,
            "grounded": False,
            "debug": {"route": "unsafe_medical_advice"},
        },
    )
