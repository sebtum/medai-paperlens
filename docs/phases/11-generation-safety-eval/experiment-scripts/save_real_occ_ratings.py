"""Scratch (hard-coded paths, documentation only).

Saves the blind ratings of the OCC-RAG-0.6B run on real retrieval (39-question screening set, stored
rerank_minilm evidence, native OCC prompt format) into one repo file, and prints which question was only
faithful, only relevant, both or neither. Refusals (exact sentence or flagged by the raters) are listed
separately.
"""
import collections
import json
from pathlib import Path

B = Path(r"C:\Users\sebas\AppData\Local\Temp\claude\8ef53501dc8e147d\649c1cad-941f-460a-aa1a-9b9c1db68005\scratchpad")
ROOT = Path(r"C:\Users\sebas\Dev\medai-paperlens")
S = B / "q7"
gold = {}
for line in open(ROOT / "data/eval/golden.jsonl", encoding="utf-8"):
    d = json.loads(line)
    gold[d["id"]] = d["type"]
key = json.load(open(S / "key_all.json"))
rated = {}
for k in (1, 2):
    for line in open(S / f"ratings_part{k}.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rated[key[str(r["item"])]["id"]] = r
run = json.load(open(B / "x" / "native" / "real39_occ-rag-0.6b.json", encoding="utf-8"))
groups = collections.defaultdict(list)
rows = []
for q in run["questions"]:
    qid, t = q["id"], gold[q["id"]]
    r = rated.get(qid)
    if r is None:
        groups["off_corpus, refuses" if t == "off_corpus" else "refuses (exact sentence)"].append(qid)
        continue
    rows.append({"run": "real39_occ-rag-0.6b", "id": qid, "faithful": bool(r["faithful"]),
                 "citations_correct": bool(r["citations_correct"]), "relevant": bool(r["relevant"]),
                 "says_not_covered": bool(r["says_not_covered"]), "note": r["note"]})
    if t == "off_corpus":
        groups["off_corpus, refuses" if r["says_not_covered"] else "off_corpus, invents answer"].append(qid)
    elif r["says_not_covered"]:
        groups["refuses (rater flagged)"].append(qid)
    elif r["faithful"] and r["relevant"]:
        groups["both"].append(qid)
    elif r["faithful"]:
        groups["only faithful"].append(qid)
    elif r["relevant"]:
        groups["only relevant"].append(qid)
    else:
        groups["neither"].append(qid)
for g in ("both", "only faithful", "only relevant", "neither", "refuses (exact sentence)", "refuses (rater flagged)",
          "off_corpus, refuses", "off_corpus, invents answer"):
    ids = groups.get(g, [])
    print(f"  {g}: {len(ids)}  {' '.join(ids)}")

meta = {"meta": {"rated_by": "fresh Claude agents (two), blind: saw only rubric, question, numbered evidence, answer",
                 "human_rater": False, "golden_set": "LLM-labelled by Claude, not human-verified",
                 "population": "every answer that is not exactly the fixed refusal sentence; 39-question screening set; "
                               "real retrieval (stored rerank_minilm top 5); native OCC prompt format",
                 "caveat": "one batch: compare with the oracle ratings only roughly. OCC answers have no [n] markers, "
                           "so citations_correct is not meaningful for them"}}
out = ROOT / "data/eval/ratings/claude_rag_real_study.jsonl"
with open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(meta) + "\n")
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("wrote", out, len(rows), "rows")
