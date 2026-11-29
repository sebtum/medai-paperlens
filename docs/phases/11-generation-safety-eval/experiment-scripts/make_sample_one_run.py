import json, sys
sys.path.insert(0, r"C:\Users\sebas\Dev\medai-paperlens")
from app.evaluation.judge import answer_sha256
from app.evaluation.golden import golden_sha256
from pathlib import Path

S = Path(sys.argv[1])
G = Path(r"C:\Users\sebas\Dev\medai-paperlens\data\eval\golden.jsonl")
name = "oracle39_occ-rag-0.6b"
run = json.load(open(S / "x" / "native" / f"{name}.json", encoding="utf-8"))
entries = []
for q in run["questions"]:
    if q["citation_check"]["status"] == "not_covered":
        continue
    entries.append({"id": q["id"], "run": name, "answer_sha256": answer_sha256(q["answer"])})
print(name, len(entries))
meta = {"seed": 7, "golden_sha256": golden_sha256(G)}
json.dump({"meta": meta, "entries": entries}, open(S / "q4" / f"sample_{name}.json", "w"), indent=1)
