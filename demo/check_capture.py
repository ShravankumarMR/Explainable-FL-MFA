"""Checks the browser feature-extraction formula (copied from index.html) reproduces CMU rows,
and that the page script parses (node --check)."""
import os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "thesis", "code"))
import numpy as np, pandas as pd

here = os.path.dirname(__file__)
html = open(os.path.join(here, "static", "index.html"), encoding="utf-8").read()
js = re.search(r"<script>(.*)</script>", html, re.S).group(1)
p = os.path.join(tempfile.gettempdir(), "page.js"); open(p, "w", encoding="utf-8").write(js)
r = subprocess.run(["node", "--check", p], capture_output=True, text=True)
print("node --check:", "ok" if r.returncode == 0 else r.stderr[:300])

row = pd.read_csv(os.path.join(here, "..", "thesis", "data", "cmu.csv")).iloc[1000, 3:].values.astype(float)
H, DD, UD = row[0::3][:11], row[1::3][:10], row[2::3][:10]
d = [0.0]
for x in DD: d.append(d[-1] + x)
u = [d[i] + row[3 * i] for i in range(11)]
f = []
for i in range(11):
    f.append(u[i] - d[i])
    if i < 10:
        f += [d[i + 1] - d[i], d[i + 1] - u[i]]
print("formula reproduces CMU row:", np.allclose(f, row, atol=1e-9))
