from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.llm.base import ModelStatusProvider
from app.llm.factory import get_answer_llm_provider, get_llm_provider

router = APIRouter()

_COLD_START_ESTIMATE_S: int = 120


class ModelStatusResponse(BaseModel):
    """`model` runs the rewrite step, `answer_model` the answer step."""

    warm: bool  # true only when both models are warm
    model: str
    estimated_warmup_seconds: int | None
    answer_model: str
    answer_model_warm: bool


@router.get("/status", response_model=ModelStatusResponse)
async def model_status(
    llm: Annotated[ModelStatusProvider, Depends(get_llm_provider)],
    answer_llm: Annotated[ModelStatusProvider, Depends(get_answer_llm_provider)],
) -> ModelStatusResponse:
    rewrite_warm = await llm.is_model_warm()
    answer_warm = (
        rewrite_warm if answer_llm is llm else await answer_llm.is_model_warm()
    )
    warm = rewrite_warm and answer_warm
    return ModelStatusResponse(
        warm=warm,
        model=llm.model,
        estimated_warmup_seconds=None if warm else _COLD_START_ESTIMATE_S,
        answer_model=answer_llm.model,
        answer_model_warm=answer_warm,
    )
