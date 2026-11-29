"""Scratch wrapper: run the generation eval with a RAG model's NATIVE prompt format.

MODE=occ     OCC-RAG: <|query_start|>Q<|query_end|> + <|source_start|><|source_id|>N text<|source_end|>,
             answer read from <|answer_start|> ... <|answer_end|>.
MODE=pleias  Pleias-RAG: same user text plus <|language_start|>\n, raw prompt (no chat template),
             answer read from <|answer_start|> ... <|answer_end|>; <ref name="N">quote</ref> becomes [N].
Everything else (questions, stored evidence, timing, citation rule, run file) is the app's own code.
The raw model output is also appended to RAW_OUT (jsonl) so the reasoning trace is kept.
"""
import json, os, re, sys

sys.path.insert(0, r"C:\Users\sebas\Dev\medai-paperlens")
import app.evaluation.generation as g
from app.workflow.generate import GenerationPrompt, _evidence_item, _fit_evidence
from app.workflow.grounding import NOT_COVERED_SENTENCE

MODE = os.environ["MODE"]
RAW_OUT = os.environ["RAW_OUT"]
NUM_PREDICT = int(os.environ.get("NUM_PREDICT", "1536"))
_prefix = re.compile(r"^\[\d+\] ")


def native_prompt(question, citations, *, template=None, budget_tokens=4000):
    items = _fit_evidence([_evidence_item(i + 1, c) for i, c in enumerate(citations)], budget_tokens)
    text = f"<|query_start|>{question}<|query_end|>\n"
    for i, item in enumerate(items, start=1):
        text += f"<|source_start|><|source_id|>{i} {_prefix.sub('', item, count=1)}<|source_end|>\n"
    if MODE == "pleias":
        text += "<|language_start|>\n"
    return GenerationPrompt(text=text, evidence_count=len(items))


_REFUSAL = re.compile(r"not enough information|unanswerable|cannot be answered|does not contain|do not contain", re.I)
_ans = re.compile(r"<\|answer_start\|>(.*?)(?:<\|answer_end\|>|$)", re.S)
_status = re.compile(r"<\|status_start\|>(.*?)<\|status_end\|>", re.S)
_ref = re.compile(r'<ref name="(?:<\|source_id\|>)?(\d+)">.*?</ref>', re.S)
_tok = re.compile(r"<\|[a-z_]+\|>|<\|im_end\|>|<\|end_of_text\|>")


_verdict = re.compile(r"(?<![A-Z])(UNANSWERABLE|ANSWERABLE)(?![A-Z])")


def clean(raw: str) -> str:
    m = _ans.search(raw)
    answer = m.group(1) if m else raw
    if not m and MODE == "pleias":
        # Special tokens are not printed; sections are separated by 3+ newlines.
        # Order: language, query analysis, query report, source analysis, source report, draft, answer.
        parts = [x for x in re.split(r"\n{3,}", raw) if x.strip()]
        answer = parts[-1] if parts else raw
        if len(parts) > 3 and any(re.fullmatch(r"\W*(refusal|unanswerable|insufficient)\W*", x, re.I) for x in parts[:-1]):
            return NOT_COVERED_SENTENCE
    elif not m:
        # Ollama does not print the special tokens, so the sections run together.
        # OCC writes the status word, then the answer: the answer is the text after the last status word.
        found = list(_verdict.finditer(raw))
        if found:
            if found[-1].group(1) == "UNANSWERABLE":
                return NOT_COVERED_SENTENCE
            answer = raw[found[-1].end():]
    answer = _ref.sub(lambda x: f"[{x.group(1)}]", answer)
    answer = re.sub(r"</?ref[^>]*>", "", answer)
    answer = _tok.sub("", answer).strip()
    st = _status.search(raw)
    unanswerable = bool(st and "UNANSWERABLE" in st.group(1).upper())
    if unanswerable or (answer and len(answer) < 60 and _REFUSAL.search(answer)):
        return NOT_COVERED_SENTENCE
    return answer


_orig_answer = g._answer


async def _answer(generator, prompt_text, options):
    raw, first_ms, total_ms = await _orig_answer(generator, prompt_text, options)
    text = clean(raw)
    with open(RAW_OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps({"raw": raw, "clean": text, "total_ms": total_ms}) + "\n")
    return text or raw[:200] or "(empty)", first_ms, total_ms


_orig_parse = g.parse_generator


def parse_generator(value):
    spec = _orig_parse(value)
    opts = dict(spec.options)
    opts["num_predict"] = NUM_PREDICT
    return g.GeneratorSpec(spec.provider, spec.model, spec.think, spec.num_ctx, opts)


g.build_generation_prompt = native_prompt
g._answer = _answer
g.parse_generator = parse_generator
g.WARMUP_PROMPT = native_prompt("ready?", []).text if False else (
    "<|query_start|>Say ready.<|query_end|>\n<|source_start|><|source_id|>1 Ready.<|source_end|>\n"
    + ("<|language_start|>\n" if MODE == "pleias" else "")
)

from scripts.eval_generation import main

sys.exit(main(sys.argv[1:]))
