"""Build an 'oracle' retrieval run: for on-corpus questions the evidence is the chunks the
question was written from (golden source_chunks), then other chunks of the labelled
sections (best grade first), up to 5. Off-corpus questions keep the real top 5.
Scratch tool: the run file is written to the scratchpad runs dir, not to data/eval/."""
import asyncio, dataclasses, json, sys
sys.path.insert(0, r"C:\Users\sebas\Dev\medai-paperlens")
from qdrant_client import models as qm
from app.evaluation.compare import load_run, save_run, QuestionRun, RunRecord
from app.evaluation.metrics import RankedHit
from app.retrieval.client import get_async_client

OUT = r"C:\Users\sebas\AppData\Local\Temp\claude\8ef53501dc8e147d\649c1cad-941f-460a-aa1a-9b9c1db68005\scratchpad\x\runs\oracle.json"
base = load_run(r"C:\Users\sebas\Dev\medai-paperlens\data\eval\runs\rerank_minilm.json")
gold = {}
for line in open(r"C:\Users\sebas\Dev\medai-paperlens\data\eval\golden.jsonl", encoding="utf-8"):
    e = json.loads(line); gold[e["id"]] = e

async def main():
    c = get_async_client()
    recs, pts, nxt = {}, None, None
    while True:
        pts, nxt = await c.scroll("papers", limit=256, offset=nxt, with_payload=True, with_vectors=False)
        for p in pts:
            pl = p.payload; recs[(pl["paper_id"], int(pl["chunk_index"]))] = (pl.get("section") or "", pl.get("chunk_type") or "text")
        if nxt is None: break
    await c.close()
    out, stats = [], []
    for q in base.questions:
        e = gold[q.id]
        if e["type"] == "off_corpus":
            out.append(q); continue
        refs = []
        for s in e["source_chunks"]:
            p, i = s.rsplit(":", 1); refs.append((p, int(i)))
        for lab in sorted(e["relevant"], key=lambda l: -l["grade"]):
            for (p, i), (sec, _t) in sorted(recs.items()):
                if p == lab["paper_id"] and sec == lab["section"] and (p, i) not in refs: refs.append((p, i))
        refs = [r for r in refs if r in recs][:5]
        hits = tuple(RankedHit(p, recs[(p, i)][0], i, recs[(p, i)][1], 1.0 - 0.01 * k) for k, (p, i) in enumerate(refs))
        stats.append((q.id, len(e["source_chunks"]), len(hits)))
        out.append(dataclasses.replace(q, hits=hits))
    meta = dataclasses.replace(base.meta, name="oracle", config={**base.meta.config, "config_name": "oracle", "note": "oracle evidence from golden source chunks; off-corpus keep real top 5"})
    save_run(RunRecord(meta=meta, questions=tuple(out)), OUT)
    print("written", OUT, "on-corpus", len(stats), "with <5 chunks:", sum(1 for _, _, n in stats if n < 5))
asyncio.run(main())
