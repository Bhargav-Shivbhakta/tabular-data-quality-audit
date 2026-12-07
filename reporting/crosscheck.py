"""Lists every decimal number in a LaTeX file that does not match a value in the result sources."""
import json
import re
import sys

import pandas as pd

tex, sources = sys.argv[1], sys.argv[2:]
allowed = set()


def add(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return
    if x != x:
        return
    for k in (0, 1, 2, 3):
        for v in (x, abs(x), x * 100, abs(x) * 100):
            allowed.add(f"{round(v, k):.{k}f}")


def walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            add(k)
            walk(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            walk(v)
    else:
        add(o)


for s in sources:
    if s.endswith(".json"):
        walk(json.load(open(s)))
    elif s.endswith(".csv"):
        walk(pd.read_csv(s).select_dtypes("number").to_numpy().ravel().tolist())
    else:
        for m in re.findall(r"-?\d+\.\d+", open(s).read()):
            add(m)

text = open(tex).read()
text = text.split("\\begin{document}", 1)[1].split("References}", 1)[0]
bad = []
for m in re.finditer(r"(?<![\w.])[-+]?\d+\.\d+", text):
    tok = m.group().lstrip("+-")
    if tok not in allowed:
        ctx = text[max(0, m.start() - 60):m.end() + 20].replace("\n", " ")
        bad.append((tok, ctx))
print(f"{len(bad)} numbers not found in sources")
for t, c in bad:
    print(f"  {t:8s} ...{c}...")
