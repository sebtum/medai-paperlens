import json, random, re, sys
from pathlib import Path
S = Path(sys.argv[1])
runs = ["oracle_v2_qwen3-0.6b", "oracle_v2_qwen3-1.7b", "v2_qwen3-0.6b", "v2_qwen3-1.7b"]
header = None; blocks = []
for r in runs:
    text = (S / f"sheets_{r}" / "sheet.md").read_text(encoding="utf-8")
    key = json.load(open(S / f"sheets_{r}" / "key.json"))
    parts = text.split("\n---\n")
    header = parts[0]
    for p in parts[1:]:
        m = re.match(r"\s*## item (\d+)", p)
        n = str(int(m.group(1)))
        body = p[m.end():]
        blocks.append((r, key[n]["id"], body))
random.Random(11).shuffle(blocks)
nparts = 3
size = -(-len(blocks) // nparts)
key_all = {}
for k in range(nparts):
    chunk = blocks[k*size:(k+1)*size]
    out = [header]
    for j, (r, qid, body) in enumerate(chunk, start=1):
        num = k*size + j
        key_all[str(num)] = {"run": r, "id": qid}
        out.append(f"\n---\n\n## item {num:03d}{body}")
    (S / f"part{k+1}.md").write_text("".join(out), encoding="utf-8")
    print(f"part{k+1}: items {k*size+1}-{k*size+len(chunk)}")
json.dump(key_all, open(S / "key_all.json", "w"), indent=1)
