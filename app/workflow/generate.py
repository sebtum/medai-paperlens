import logging
import time
from dataclasses import dataclass

from langgraph.config import get_stream_writer
from langgraph.types import StreamWriter

from app.llm.base import LlmProvider
from app.models.query import Citation
from app.workflow.grounding import NOT_COVERED_SENTENCE
from app.workflow.state import WorkflowState

logger = logging.getLogger(__name__)

# Prompt "v2" (Phase 11, T8): asks for a short answer with a [n] marker after every
# sentence and for the fixed not-covered sentence when the evidence does not answer.
# The eval registry keeps a frozen copy (PROMPT_V2) and a test pins both to each other.
_PROMPT = (
    "Answer the question using only the evidence below. "
    "Do not give personal medical advice.\n\n"
    "Rules:\n"
    "- Write a short answer of 2 to 4 sentences.\n"
    "- End every sentence with the number of the evidence item it comes from, "
    "like [1] or [3].\n"
    "- Use only facts that are written in the evidence. Add nothing else.\n"
    "- If the evidence does not answer the question, write only this sentence: "
    f"{NOT_COVERED_SENTENCE}\n\n"
    "Question: {question}\n\nEvidence:\n{evidence}\n\nAnswer:"
)

_ERROR_ANSWER = "An error occurred while generating the answer. Please try again later."

# Evidence is sized against the model's context window (OLLAMA_NUM_CTX, default 8192):
# the budget leaves room for the prompt, the question and the answer. Five chunks of at
# most 512 tokens stay well under it, so the guard is only a safety net.
DEFAULT_EVIDENCE_BUDGET_TOKENS = 4000
_CHARS_PER_TOKEN = 3  # conservative: scientific text with numbers and symbols
_SEPARATOR = "\n\n"


def _evidence_item(index: int, citation: Citation) -> str:
    """`[n] Title — Section (p. 3)`, then the excerpt; missing fields are left out."""
    label = f"[{index}] {citation.title}"
    if citation.section:
        label += f" — {citation.section}"
    if citation.page is not None:
        label += f" (p. {citation.page})"
    return f"{label}\n{citation.excerpt}"


def _estimated_tokens(text: str) -> int:
    return -(-len(text) // _CHARS_PER_TOKEN)


def _fit_evidence(items: list[str], budget_tokens: int) -> list[str]:
    """Keep the highest-ranked items that fit; whole items are dropped, never cut.

    The top item is always kept, so a question with citations is never sent without
    evidence.
    """
    kept: list[str] = []
    used = 0
    for item in items:
        cost = _estimated_tokens(item + _SEPARATOR)
        if kept and used + cost > budget_tokens:
            break
        kept.append(item)
        used += cost
    if len(kept) < len(items):
        logger.warning(
            "generate_node: evidence over budget (%d tokens), dropped %d of %d items",
            budget_tokens,
            len(items) - len(kept),
            len(items),
        )
    return kept


@dataclass(frozen=True)
class GenerationPrompt:
    """The prompt sent to the model and how many evidence items it contains.

    `evidence_count` is the number of items that survived the budget guard: the
    numbering [1..n] the model sees.
    """

    text: str
    evidence_count: int


def build_generation_prompt(
    question: str,
    citations: list[Citation],
    *,
    template: str = _PROMPT,
    budget_tokens: int = DEFAULT_EVIDENCE_BUDGET_TOKENS,
) -> GenerationPrompt:
    """Build the answer prompt; the app and the generation eval both call this."""
    evidence = _fit_evidence(
        [_evidence_item(i + 1, c) for i, c in enumerate(citations)], budget_tokens
    )
    return GenerationPrompt(
        text=template.format(question=question, evidence=_SEPARATOR.join(evidence)),
        evidence_count=len(evidence),
    )


def _stream_writer() -> StreamWriter:
    """LangGraph custom-event writer; a no-op when called outside a graph run."""
    try:
        return get_stream_writer()
    except RuntimeError, KeyError:
        return lambda _chunk: None


def make_generate_node(
    llm: LlmProvider, *, evidence_budget_tokens: int = DEFAULT_EVIDENCE_BUDGET_TOKENS
):
    async def generate_node(state: WorkflowState) -> dict:
        if not state["citations"]:
            logger.info("generate_node: no citations, skipping LLM call")
            return {"answer": "No relevant papers found."}

        prompt = build_generation_prompt(
            state["question"],
            state["citations"],
            budget_tokens=evidence_budget_tokens,
        )
        logger.info(
            "generate_node: start (%d of %d citations)",
            prompt.evidence_count,
            len(state["citations"]),
        )
        t0 = time.monotonic()
        write = _stream_writer()
        tokens: list[str] = []
        try:
            async for token in llm.stream(prompt.text):
                tokens.append(token)
                write({"type": "token", "text": token})
        except Exception:
            logger.exception(
                "LLM-Generierung fehlgeschlagen (%.1fs)", time.monotonic() - t0
            )
            write({"type": "error", "message": _ERROR_ANSWER})
            return {"answer": _ERROR_ANSWER}
        answer = "".join(tokens).strip()

        elapsed = time.monotonic() - t0
        if not answer:
            logger.warning(
                "generate_node: LLM returned empty string after %.1fs", elapsed
            )
            return {"answer": _ERROR_ANSWER}

        logger.info("generate_node: done in %.1fs (%d chars)", elapsed, len(answer))
        return {"answer": answer}

    return generate_node
