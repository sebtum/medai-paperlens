import json, random, re, sys
from pathlib import Path

S = Path(sys.argv[1])
text = (S / "sheets" / "sheet.md").read_text(encoding="utf-8")
key = json.load(open(S / "sheets" / "key.json"))
parts = text.split("\n---\n")
header = parts[0]
blocks = []
for p in parts[1:]:
    m = re.match(r"\s*## item (\d+)", p)
    n = str(int(m.group(1)))
    blocks.append((key[n]["run"], key[n]["id"], p[m.end():]))
random.Random(43).shuffle(blocks)
nparts = 2
size = -(-len(blocks) // nparts)
key_all = {}
for k in range(nparts):
    chunk = blocks[k * size:(k + 1) * size]
    out = [header]
    for j, (r, qid, body) in enumerate(chunk, start=1):
        num = k * size + j
        key_all[str(num)] = {"run": r, "id": qid}
        out.append(f"\n---\n\n## item {num:03d}{body}")
    (S / f"part{k + 1}.md").write_text("".join(out), encoding="utf-8")
    print(f"part{k + 1}: items {k * size + 1}-{k * size + len(chunk)}")
json.dump(key_all, open(S / "key_all.json", "w"), indent=1)
