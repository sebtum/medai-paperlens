import json, re, sys, collections, statistics
from pathlib import Path

S = Path(sys.argv[1])
ROOT = Path(r"C:\Users\sebas\Dev\medai-paperlens")
runs = {"Granite-4-micro": "v2_granite4-micro", "qwen3:0.6b": "v2_qwen3-0.6b"}
gold = {}
for l in open(ROOT / "data/eval/golden.jsonl", encoding="utf-8"):
    d = json.loads(l); gold[d["id"]] = d
key = json.load(open(S / "key_all.json"))
rated = {}
for k in (1, 2, 3, 4):
    for l in open(S / f"ratings_part{k}.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            kk = key[str(r["item"])]
            rated[(kk["run"], kk["id"])] = r
data = {n: json.load(open(S / "gen" / f"{f}.json", encoding="utf-8")) for n, f in runs.items()}
print("rated", len(rated), "of", len(key))

sent_re = re.compile(r"(?<=[.!?])\s+")
mark = re.compile(r"\[(\d+)\]")
out = {}
for name, f in runs.items():
    qs = data[name]["questions"]
    st = collections.Counter(q["citation_check"]["status"] for q in qs)
    on = [q for q in qs if gold[q["id"]]["type"] != "off_corpus"]
    off = [q for q in qs if gold[q["id"]]["type"] == "off_corpus"]
    def info(q):
        exact = q["citation_check"]["status"] == "not_covered"
        r = rated.get((f, q["id"]))
        refuses = exact or bool(r and r["says_not_covered"])
        return exact, r, refuses
    # answerable
    a_ref_exact = a_ref_any = 0
    ans = []
    for q in on:
        exact, r, refuses = info(q)
        a_ref_exact += exact; a_ref_any += refuses
        if not refuses:
            ans.append((q, r))
    c = collections.Counter()
    for q, r in ans:
        c["n"] += 1
        for fld in ("faithful", "citations_correct", "relevant"):
            c[fld] += bool(r[fld])
        c["fr"] += bool(r["faithful"] and r["relevant"])
        c["all3"] += bool(r["faithful"] and r["relevant"] and r["citations_correct"])
    # off corpus
    o_exact = o_any = o_clean = o_hall = 0
    for q in off:
        exact, r, refuses = info(q)
        o_exact += exact; o_any += refuses
        if refuses:
            o_clean += bool(exact or r["faithful"])  # refusal that adds no unsupported claim
        else:
            o_hall += 1
    # by type, faithful+relevant over all questions of the type
    bytype = collections.defaultdict(lambda: [0, 0])
    for q in on:
        exact, r, refuses = info(q)
        t = gold[q["id"]]["type"]
        bytype[t][1] += 1
        if not refuses and r["faithful"] and r["relevant"]:
            bytype[t][0] += 1
    # numbering
    sent_tot = sent_m = only1 = cited_ans = src_hit = paper_hit = ans_on = 0
    for q, r in ans:
        sents = [s for s in sent_re.split(q["answer"].strip()) if s.strip()]
        sent_tot += len(sents); sent_m += sum(bool(mark.search(s)) for s in sents)
        nums = set(int(n) for n in mark.findall(q["answer"]))
        valid = {n for n in nums if 1 <= n <= len(q["evidence"])}
        if nums:
            cited_ans += 1
            only1 += valid == {1} and len(nums) == len(valid)
        g = gold[q["id"]]
        if valid:
            ans_on += 1
            src = {(s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1])) for s in g["source_chunks"]}
            papers = {l["paper_id"] for l in g["relevant"]}
            cites = [tuple(q["evidence"][n - 1]) for n in valid]
            src_hit += any(x in src for x in cites)
            paper_hit += any(x[0] in papers for x in cites)
    times = [q["total_ms"] / 1000 for q in qs]
    ftimes = [q["first_token_ms"] / 1000 for q in qs]
    words = [len(q["answer"].split()) for q in qs if not info(q)[0]]
    out[name] = dict(st=st, a_ref_exact=a_ref_exact, a_ref_any=a_ref_any, c=c, n_ans=len(ans), o_exact=o_exact,
                     o_any=o_any, o_clean=o_clean, o_hall=o_hall, bytype=bytype,
                     sent=(sent_m, sent_tot), only1=(only1, cited_ans), src=(src_hit, ans_on), paper=(paper_hit, ans_on),
                     med=statistics.median(times), p90=sorted(times)[int(0.9 * len(times))], ft=statistics.median(ftimes),
                     words=statistics.median(words) if words else 0)

for n, o in out.items():
    print("\n==", n)
    print("rule status", dict(o["st"]))
    print(f"answerable(45): refuses exact={o['a_ref_exact']} any(claude)={o['a_ref_any']} answered={o['n_ans']}")
    c = o["c"]
    print(f"  of answered: faithful {c['faithful']}/{c['n']} relevant {c['relevant']}/{c['n']} cites_ok {c['citations_correct']}/{c['n']} faithful+relevant {c['fr']} all3 {c['all3']}")
    print(f"  per 45: faithful+relevant {c['fr']}/45  all3 {c['all3']}/45")
    print(f"off-corpus(20): exact refusal {o['o_exact']} any refusal {o['o_any']} refusal without extra claim {o['o_clean']} answered(hallucinated) {o['o_hall']}")
    print("by type f+r passes:", {t: f"{a}/{b}" for t, (a, b) in o["bytype"].items()})
    print(f"numbering (answered, with valid marker): source chunk {o['src'][0]}/{o['src'][1]}  right paper {o['paper'][0]}/{o['paper'][1]}  only [1] {o['only1'][0]}/{o['only1'][1]}  sentences with marker {o['sent'][0]}/{o['sent'][1]}")
    print(f"time: median {o['med']:.1f}s p90 {o['p90']:.1f}s first token median {o['ft']:.1f}s; median words {o['words']}")
json.dump({n: {k: (dict(v) if isinstance(v, (collections.Counter, collections.defaultdict)) else v) for k, v in o.items()} for n, o in out.items()}, open(S / "compare2.json", "w"), indent=1, default=list)
