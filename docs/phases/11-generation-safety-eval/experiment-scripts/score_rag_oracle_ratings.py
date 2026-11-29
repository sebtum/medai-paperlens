import json, collections, statistics, sys
from pathlib import Path

S = Path(sys.argv[1])
gold = {}
for l in open(r"C:\Users\sebas\Dev\medai-paperlens\data\eval\golden.jsonl", encoding="utf-8"):
    d = json.loads(l)
    gold[d["id"]] = d
key = json.load(open(S / "key_all.json"))
rated = {}
for k in (1, 2):
    for l in open(S / f"ratings_part{k}.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            rated[key[str(r["item"])]["id"]] = r
run = json.load(open(S.parent / "x" / "native" / "oracle39_occ-rag-0.6b.json", encoding="utf-8"))
print("rated", len(rated), "of", len(key))

bytype = collections.defaultdict(collections.Counter)
for q in run["questions"]:
    t = gold[q["id"]]["type"]
    c = bytype[t]
    c["n"] += 1
    if q["citation_check"]["status"] == "not_covered":
        c["refuse_exact"] += 1
        continue
    r = rated[q["id"]]
    if r["says_not_covered"]:
        c["refuse_rater"] += 1
        continue
    c["answered"] += 1
    c["faithful"] += bool(r["faithful"])
    c["relevant"] += bool(r["relevant"])
    c["fr"] += bool(r["faithful"] and r["relevant"])
tot = collections.Counter()
for t, c in bytype.items():
    print(t, dict(c))
    if t != "off_corpus":
        tot.update(c)
print("answerable total", dict(tot))
print("median seconds", statistics.median(q["total_ms"] / 1000 for q in run["questions"]))
for q in run["questions"]:
    r = rated.get(q["id"])
    if r and gold[q["id"]]["type"] == "off_corpus":
        print("OFF", q["id"], r["faithful"], r["relevant"], r["says_not_covered"], r["note"])
for q in run["questions"]:
    r = rated.get(q["id"])
    if r and not (r["faithful"] and r["relevant"]) and gold[q["id"]]["type"] != "off_corpus":
        print("BAD", q["id"], gold[q["id"]]["type"], r["faithful"], r["relevant"], r["says_not_covered"], r["note"])
