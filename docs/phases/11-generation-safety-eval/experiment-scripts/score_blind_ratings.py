import json, sys, collections
from pathlib import Path
S = Path(sys.argv[1])
key = json.load(open(S / "key_all.json"))
rows = {}
for k in (1, 2, 3):
    for l in open(S / f"ratings_part{k}.jsonl", encoding="utf-8"):
        l = l.strip()
        if l:
            r = json.loads(l); rows[str(r["item"])] = r
print("rated", len(rows), "of", len(key), "missing", sorted(set(key) - set(rows), key=int)[:5])
gold = {}
for l in open(r"data/eval/golden.jsonl", encoding="utf-8"):
    d = json.loads(l); gold[d["id"]] = d
tot = collections.defaultdict(lambda: collections.Counter())
good = collections.defaultdict(set); allq = collections.defaultdict(set)
for n, r in rows.items():
    run, qid = key[n]["run"], key[n]["id"]
    c = tot[run]; c["n"] += 1
    for f in ("faithful", "citations_correct", "relevant", "says_not_covered"):
        c[f] += bool(r[f])
    ok = r["faithful"] and r["relevant"] and r["citations_correct"]
    c["good"] += bool(ok)
    c["good_nocite"] += bool(r["faithful"] and r["relevant"])
    allq[run].add(qid)
    if ok: good[run].add(qid)
for run in ["v2_qwen3-0.6b", "oracle_v2_qwen3-0.6b", "v2_qwen3-1.7b", "oracle_v2_qwen3-1.7b"]:
    c = tot[run]
    print(f"{run}: answered={c['n']} faithful={c['faithful']} relevant={c['relevant']} cites_ok={c['citations_correct']} says_not_covered_too={c['says_not_covered']} faithful+relevant={c['good_nocite']} all3={c['good']} (of 45 answerable)")
json.dump({r: sorted(g) for r, g in good.items()}, open(S / "good.json", "w"))
