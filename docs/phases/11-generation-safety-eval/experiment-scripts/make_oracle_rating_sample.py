import json, sys
sys.path.insert(0, r"C:\Users\sebas\Dev\medai-paperlens")
from app.evaluation.judge import answer_sha256
from app.evaluation.golden import golden_sha256
from pathlib import Path
S = Path(sys.argv[1])
gold = {}
for l in open(r"C:\Users\sebas\Dev\medai-paperlens\data\eval\golden.jsonl", encoding="utf-8"):
    d = json.loads(l); gold[d["id"]] = d
entries = []
for name in ["oracle_v2_qwen3-0.6b", "oracle_v2_qwen3-1.7b", "v2_qwen3-0.6b", "v2_qwen3-1.7b"]:
    run = json.load(open(S / "gen" / f"{name}.json", encoding="utf-8"))
    for q in run["questions"]:
        if gold[q["id"]]["type"] == "off_corpus": continue
        if q["citation_check"]["says_not_covered"]: continue
        entries.append({"id": q["id"], "run": name, "answer_sha256": answer_sha256(q["answer"])})
print(len(entries))
meta = {"seed": 7, "golden_sha256": golden_sha256(Path(r"C:\Users\sebas\Dev\medai-paperlens\data\eval\golden.jsonl"))}
json.dump({"meta": meta, "entries": entries}, open(S / "sample.json", "w"), indent=1)
