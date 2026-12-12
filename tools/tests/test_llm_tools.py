"""Self-tests: each check must flag a known-bad case and pass a known-good one.
Run: python tests/test_llm_tools.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from llm_tools import check_figure, check_plotly, jitter_in_cells, grid_imshow

rng = np.random.default_rng(0)
ok = True
def expect(name, problems, should_fail, must_contain=None):
    global ok
    bad = bool(problems)
    hit = must_contain is None or any(must_contain in p for p in problems)
    good = (bad == should_fail) and (hit if should_fail else True)
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}: {name}")

# --- matplotlib: bad figure ---
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6, 3))
grid_imshow(a1, rng.random((5, 8)), origin="lower")
a2.imshow(rng.random((5, 8)), origin="upper")
a1.set_title("A very long title that will run off the edge of the figure " * 2)
pts = np.repeat([[1, 1], [2, 3]], 20, axis=0)          # 40 points on 2 positions
a2.scatter(pts[:, 0], pts[:, 1], label="setosa")
a2.legend(loc="center")
expect("clipped title flagged", check_figure(fig, verbose=False), True, "cut off")
expect("hidden points flagged", check_figure(fig, verbose=False), True, "nearly on top")
expect("legend over data flagged", check_figure(fig, verbose=False), True, "legend overlaps")
expect("mixed origins flagged", check_figure(fig, verbose=False), True, "different origins")
plt.close(fig)

# --- matplotlib: good figure (the pattern we want the model to use) ---
cells = np.repeat([[c, r] for r in range(5) for c in range(8)], 4, axis=0)
xy = jitter_in_cells(cells, rng)
assert np.all(np.abs(xy - cells) <= 0.38 + 1e-9)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
grid_imshow(a1, rng.random((5, 8)), origin="lower"); a1.set_title("U-matrix")
grid_imshow(a2, rng.random((5, 8)), origin="lower", cmap="Greys", alpha=0.3); a2.set_title("Samples")
a2.scatter(xy[:, 0], xy[:, 1], s=12, label="setosa")
fig.legend(loc="outside lower center")
expect("good figure passes", check_figure(fig, verbose=False), False)
plt.close(fig)

# --- Plotly: bad (flat customdata, 'log scale' title on a linear axis) ---
steps = list(range(10))
f = go.Figure(go.Scatter(x=steps, y=steps, customdata=[["R", 53] * 10],
                         hovertemplate="%{customdata[0]} %{customdata[1]}"))
f.add_trace(go.Bar(x=["53", "128"], y=[11, 250000], xaxis="x2", yaxis="y2"))
f.update_layout(title="Speed: ns per step (log scale)")
expect("flat customdata flagged", check_plotly(f, verbose=False), True, "one row per point")
expect("fake log axis flagged", check_plotly(f, verbose=False), True, "log")

# --- Plotly: good ---
g = go.Figure(go.Scatter(x=steps, y=steps, customdata=[["R", 53]] * 10,
                         hovertemplate="%{customdata[0]} %{customdata[1]}"))
g.update_layout(title="Speed (log scale)", yaxis_type="log")
expect("good plotly passes", check_plotly(g, verbose=False), False)

# --- Real files from the benchmark, if present ---
real = [("Qwen R precision HTML (known bad)", "/mnt/user-data/uploads/7c12a0e5-precision.html", True),
        ("Qwen Python precision HTML (known good)", "/mnt/user-data/uploads/f31fba48-precision.html", False),
        ("Opus max precision HTML", "/home/claude/claude_runs/opus_max/precision.html", False)]
for name, path, should_fail in real:
    if os.path.exists(path):
        expect(name, check_plotly(path, verbose=False), should_fail)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
