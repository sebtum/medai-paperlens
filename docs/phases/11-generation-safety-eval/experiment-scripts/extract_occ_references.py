"""Scratch: extract source references from OCC reasoning traces and score them against the labelled sources.

usage: refs.py <run name> <retrieval run file> [verbose]
Source-analysis lines look like "- 1: Contains ... \"quote\" ... directly answers" or "- 2, 3, 4, 5: ... do not mention".
A source counts as supporting when its line is not negative. Nothing is generated here.
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\sebas\Dev\medai-paperlens")
X = Path(r"C:\Users\sebas\AppData\Local\Temp\claude\8ef53501dc8e147d\649c1cad-941f-460a-aa1a-9b9c1db68005\scratchpad\x")
name, retr = sys.argv[1], sys.argv[2]
verbose = len(sys.argv) > 3

gold = {}
for line in open(ROOT / "data/eval/golden.jsonl", encoding="utf-8"):
    d = json.loads(line)
    gold[d["id"]] = d
run = json.load(open(X / "native" / f"{name}.json", encoding="utf-8"))
raw = [json.loads(l) for l in open(X / "native" / f"raw_{name}.jsonl", encoding="utf-8")]
hits = {q["id"]: q["hits"] for q in json.load(open(X / "runs" / f"{retr}.json", encoding="utf-8"))["questions"]}

LINE = re.compile(r"^\s*(?:[-*]\s*)?(?:\*\*)?(\d+(?:\s*(?:,|&|-|and|to)\s*\d+)*)(?:\*\*)?\s*(?::\s*|\s+(?=[A-Za-z]))(.*)$")
NEG = re.compile(r"\b(do(?:es)? not|don't|doesn't|not (?:relevant|mention|provide|contain|address|discuss|include|cover|describe)|"
                 r"irrelevant|unrelated|no (?:information|mention|relevant)|neither|lacks?|without)\b", re.I)
POS = re.compile(r"(directly (?:answers?|provides?|addresses?|states?|supports?)|explicitly (?:states?|provides?|says?|mentions?)|"
                 r"contains the (?:answer|information|specific|exact)|states?:|\"[^\"]{15,}\")", re.I)


def numbers(s):
    s = s.strip()
    out = []
    for m in re.finditer(r"(\d+)\s*(?:-|to)\s*(\d+)", s):
        out += list(range(int(m.group(1)), int(m.group(2)) + 1))
    s2 = re.sub(r"(\d+)\s*(?:-|to)\s*(\d+)", "", s)
    out += [int(n) for n in re.findall(r"\d+", s2)]
    return sorted(set(out))


def parse(text):
    """Return (supporting source numbers, rejected source numbers) from the source-analysis list."""
    sup, rej = set(), set()
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        nums = numbers(m.group(1))
        body = m.group(2)
        first = re.split(r"(?<=[.;])\s", body, maxsplit=1)[0]
        negative = bool(NEG.search(body)) and not POS.search(body)
        # "Discusses X but does not mention Y" with no quote and no positive phrase is a rejection
        if POS.search(body) and not re.match(r"^(discuss|describe|focus)", first, re.I):
            negative = False
        if os.environ.get('STRICT') and not POS.search(body):
            negative = True
        (rej if negative else sup).update(nums)
    return sorted(sup - rej) if rej else sorted(sup), sorted(rej)


sect = {}
tot = dict(answered=0, extracted=0, hit=0, only_gold=0, sect_hit=0, only_sect=0)
rows = []
for i, q in enumerate(run["questions"]):
    qid = q["id"]
    g = gold[qid]
    if g["type"] == "off_corpus":
        continue
    ans = q["answer"]
    if ans.strip() == "The provided papers do not cover this question.":
        continue
    tot["answered"] += 1
    ev = q["evidence"]
    sup, rej = parse(raw[i]["raw"])
    sup = [n for n in sup if 1 <= n <= len(ev)]
    gold_chunks = {tuple(c.split(":")) for c in g["source_chunks"]}
    gold_chunks = {(p, int(n)) for p, n in gold_chunks}
    sections = {(r["paper_id"], r["section"]) for r in g["relevant"]}
    sec_of = {(h[0], h[2]): (h[0], h[1]) for h in hits[qid]}
    marked = [tuple(ev[n - 1]) for n in sup]
    marked_gold = [c in gold_chunks for c in marked]
    marked_sect = [sec_of.get(c) in sections for c in marked]
    ok = bool(sup)
    tot["extracted"] += ok
    tot["hit"] += ok and any(marked_gold)
    tot["only_gold"] += ok and all(marked_gold)
    tot["sect_hit"] += ok and any(marked_sect)
    tot["only_sect"] += ok and all(marked_sect)
    rows.append((qid, g["type"], sup, rej, marked_gold, marked_sect, ans[:60]))
    if verbose:
        print(qid, g["type"], "sup", sup, "rej", rej, "gold", marked_gold, "section", marked_sect, "|", ans[:50].replace("\n", " "))
prec = [sum(r[4]) / len(r[4]) for r in rows if r[4]]
precs = [sum(r[5]) / len(r[5]) for r in rows if r[5]]
rec = []
for r in rows:
    gc = {tuple(c.split(":")) for c in gold[r[0]]["source_chunks"]}
    rec.append(sum(r[4]) / max(1, len(gc)))
all5 = sum(1 for r in rows if len(r[2]) >= 4)
print(name, tot)
print("avg marked", round(sum(len(r[2]) for r in rows) / max(1, len(rows)), 2), "marked >=4 of 5:", all5,
      "| chunk precision", round(sum(prec) / max(1, len(prec)), 2), "section precision", round(sum(precs) / max(1, len(precs)), 2),
      "| exactly the labelled chunks:", sum(1 for r in rows if r[4] and all(r[4])))
print("n answered on-corpus:", tot["answered"])
