import json, re, sys, collections, statistics
X, S = sys.argv[1], sys.argv[2]
L = lambda p: json.load(open(p, encoding="utf-8"))
runs = {
 "v1 0.6b (old prompt)": L("data/eval/gen_runs/v1_qwen3-0.6b.json"),
 "v2 0.6b real": L("data/eval/gen_runs/v2_qwen3-0.6b.json"),
 "v2 0.6b oracle": L(X + "/gen/oracle_v2_qwen3-0.6b.json"),
 "v2 1.7b real": L("data/eval/gen_runs/v2_qwen3-1.7b.json"),
 "v2 1.7b oracle": L(X + "/gen/oracle_v2_qwen3-1.7b.json"),
}
gold = {}
for l in open("data/eval/golden.jsonl", encoding="utf-8"):
    d = json.loads(l); gold[d["id"]] = d
key = json.load(open(S + "/key_all.json"))
rated = {}
for k in (1, 2, 3):
    for l in open(S + f"/ratings_part{k}.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l); rated[(key[str(r["item"])]["run"], key[str(r["item"])]["id"])] = r
runkey = {"v2 0.6b real": "v2_qwen3-0.6b", "v2 0.6b oracle": "oracle_v2_qwen3-0.6b", "v2 1.7b real": "v2_qwen3-1.7b", "v2 1.7b oracle": "oracle_v2_qwen3-1.7b"}
sent_re = re.compile(r"(?<=[.!?])\s+")
mark = re.compile(r"\[(\d+)\]")
hdr = ["run", "ok", "not cov.", "no mark.", "bad mark.", "para no mark", "sent. w/ marker", "cites only [1]", "cites a source chunk", "cites right paper", "rater: cites correct"]
print(" | ".join(hdr))
for name, r in runs.items():
    qs = r["questions"]
    st = collections.Counter(q["citation_check"]["status"] for q in qs)
    sent_tot = sent_m = 0
    only1 = cited_ans = src_hit = paper_hit = ans_on = 0
    for q in qs:
        if q["citation_check"]["says_not_covered"]: continue
        sents = [s for s in sent_re.split(q["answer"].strip()) if s.strip()]
        sent_tot += len(sents); sent_m += sum(bool(mark.search(s)) for s in sents)
        nums = set(int(n) for n in mark.findall(q["answer"]))
        valid = {n for n in nums if 1 <= n <= len(q["evidence"])}
        if nums:
            cited_ans += 1
            only1 += valid == {1} and len(nums) == len(valid)
        g = gold[q["id"]]
        if g["type"] != "off_corpus" and valid:
            ans_on += 1
            src = {tuple([s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1])]) for s in g["source_chunks"]}
            papers = {l["paper_id"] for l in g["relevant"]}
            cites = [tuple(q["evidence"][n - 1]) for n in valid]
            src_hit += any(c in src for c in cites)
            paper_hit += any(c[0] in papers for c in cites)
    rk = runkey.get(name)
    if rk:
        rr = [v for (run, qid), v in rated.items() if run == rk]
        rc = f"{sum(v['citations_correct'] for v in rr)}/{len(rr)}"
    else:
        rc = "not rated"
    print(f"{name} | {st['ok']} | {st['not_covered']} | {st['no_markers']} | {st['bad_marker']} | {st['uncited_paragraph']} | {sent_m}/{sent_tot} | {only1}/{cited_ans} | {src_hit}/{ans_on} | {paper_hit}/{ans_on} | {rc}")
