"""Scratch (hard-coded paths, documentation only).

Merges the blind ratings of the three native-format RAG oracle runs (OCC-RAG-0.6B, OCC-RAG-1.7B,
Pleias-RAG-350M, 39-question screening set) into one repo file, and prints which question was only
faithful, only relevant, both, or neither. Refusals (exact fixed sentence or flagged by the raters)
are listed separately.
"""
import collections
import json
from pathlib import Path

B = Path(r"C:\Users\sebas\AppData\Local\Temp\claude\8ef53501dc8e147d\649c1cad-941f-460a-aa1a-9b9c1db68005\scratchpad")
ROOT = Path(r"C:\Users\sebas\Dev\medai-paperlens")
gold = {}
for line in open(ROOT / "data/eval/golden.jsonl", encoding="utf-8"):
    d = json.loads(line)
    gold[d["id"]] = d["type"]

RUNS = [("oracle39_occ-rag-0.6b", "q4", 2), ("oracle39_occ-rag-1.7b", "q6", 2), ("oracle39_pleias-rag-350m", "q5", 2)]
rows = []
summary = {}
for name, folder, nparts in RUNS:
    S = B / folder
    key = json.load(open(S / "key_all.json"))
    rated = {}
    for k in range(1, nparts + 1):
        for line in open(S / f"ratings_part{k}.jsonl", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rated[key[str(r["item"])]["id"]] = r
    run = json.load(open(B / "x" / "native" / f"{name}.json", encoding="utf-8"))
    groups = collections.defaultdict(list)
    for q in run["questions"]:
        qid, t = q["id"], gold[q["id"]]
        r = rated.get(qid)
        if r is None:
            groups["refuses (exact sentence)"].append(qid)
            continue
        rows.append({"run": name, "id": qid, "faithful": bool(r["faithful"]),
                     "citations_correct": bool(r["citations_correct"]), "relevant": bool(r["relevant"]),
                     "says_not_covered": bool(r["says_not_covered"]), "note": r["note"]})
        if t == "off_corpus":
            groups["off_corpus, refuses (rater)" if r["says_not_covered"] else "off_corpus, invents answer"].append(qid)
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
    summary[name] = groups
    print("\n==", name)
    for g in ("both", "only faithful", "only relevant", "neither", "refuses (exact sentence)",
              "refuses (rater flagged)", "off_corpus, refuses (rater)", "off_corpus, invents answer"):
        ids = groups.get(g, [])
        # exact-sentence refusals of off-corpus questions are listed under their own heading above
        print(f"  {g}: {len(ids)}  {' '.join(ids)}")

meta = {"meta": {"rated_by": "fresh Claude agents (two per run), blind: saw only rubric, question, numbered evidence, answer",
                 "human_rater": False, "golden_set": "LLM-labelled by Claude, not human-verified",
                 "population": "every answer that is not exactly the fixed refusal sentence; 39-question screening set; "
                               "oracle (perfect) evidence; native prompt format of each model",
                 "caveat": "one batch per run: compare runs only roughly. OCC answers have no [n] markers, so "
                           "citations_correct is not meaningful for them"}}
out = ROOT / "data/eval/ratings/claude_rag_oracle_study.jsonl"
with open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(meta) + "\n")
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("\nwrote", out, len(rows), "rows")
