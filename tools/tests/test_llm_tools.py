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


# --- hidden-point check: neighbour search must equal brute force ---
from llm_tools.plotcheck import _close_point_mask
def _brute(p, t):
    d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)); np.fill_diagonal(d, np.inf)
    return d.min(1) < t
same = True
for trial in range(200):
    n = int(rng.integers(2, 300)); pts_ = rng.random((n, 2)) * rng.choice([5, 50, 500])
    if trial % 3 == 0: pts_[: n // 4] = pts_[n // 4: 2 * (n // 4)]
    if trial % 5 == 0: pts_ = np.round(pts_)
    t = float(rng.choice([0.5, 2.0, 7.3]))
    same &= np.array_equal(_brute(pts_, t), _close_point_mask(pts_, t))
expect("neighbour search == brute force (200 random cases)", [] if same else ["mismatch"], False)
import time as _time
_t0 = _time.time(); _close_point_mask(rng.random((240_000, 2)) * [600, 400], 1.0)
expect("240,000 points checked in under 5 s", [] if _time.time() - _t0 < 5 else ["slow"], False)

# --- hidden lines ---
xs = np.arange(50); ys = np.sin(xs / 5)
fig, ax = plt.subplots()
ax.plot(xs, ys, label="gmpy2 256"); ax.plot(xs, ys, label="mpmath 256")
expect("identical solid lines flagged", check_figure(fig, verbose=False), True, "completely hidden")
plt.close(fig)
fig, ax = plt.subplots()
ax.plot(xs, ys, "--", label="gmpy2"); ax.plot(xs, ys, "--", label="mpmath")
expect("identical dashed lines flagged", check_figure(fig, verbose=False), True, "completely hidden")
plt.close(fig)
fig, ax = plt.subplots()
ax.plot(xs, ys, lw=4, label="gmpy2"); ax.plot(xs, ys, lw=1.2, label="mpmath")
ax.plot(xs, ys + 0.3, label="other"); ax.plot(xs, ys + 0.6, label="dashed on top")
ax.plot(xs, ys + 0.6, ":", lw=3, label="dotted over solid")
expect("thin-over-thick and dotted-over-solid pass", check_figure(fig, verbose=False), False)
plt.close(fig)

# --- Plotly animations ---
def anim(bad_slider=False, bad_traces=False, free_axis=False):
    a = go.Figure([go.Scatter(x=[0, 1], y=[0, 1], name="static"), go.Scatter(x=[0], y=[0], name="moving")])
    a.frames = [go.Frame(name=f"f{i}", traces=[1], data=[go.Scatter(x=[i], y=[i])] + ([go.Scatter()] if bad_traces and i == 2 else []))
                for i in range(5)]
    steps = [dict(method="animate", label=str(i), args=[[f"f{i}" if not (bad_slider and i == 3) else "nope"]])
             for i in range(5)]
    a.update_layout(sliders=[dict(steps=steps)],
                    updatemenus=[dict(type="buttons", buttons=[dict(label="Play", method="animate", args=[None])])])
    if not free_axis:
        a.update_xaxes(range=[0, 5]); a.update_yaxes(range=[0, 5])
    return a
expect("good animation passes", check_plotly(anim(), verbose=False), False)
expect("slider to missing frame flagged", check_plotly(anim(bad_slider=True), verbose=False), True, "do not exist")
expect("frame trace count mismatch flagged", check_plotly(anim(bad_traces=True), verbose=False), True, "trace index")
expect("animated axis without range flagged", check_plotly(anim(free_axis=True), verbose=False), True, "no fixed range")
big = go.Figure(go.Scatter(x=np.arange(150_000), y=np.zeros(150_000), mode="markers"))
expect("huge non-WebGL scatter flagged", check_plotly(big, verbose=False), True, "Scattergl")

# --- Real file from this repo (Qwen's C++ precision HTML, hover built correctly) ---
here = os.path.dirname(os.path.abspath(__file__))
real = os.path.join(here, "..", "..", "results", "precision", "precision_interactive.html")
if os.path.exists(real):
    expect("repo HTML (Qwen C++ precision) passes", check_plotly(real, verbose=False), False)
explorer = os.path.join(here, "..", "..", "results", "logistic_plotly", "logistic_explorer.html")
if os.path.exists(explorer):
    expect("repo HTML (logistic explorer, 80 frames) passes", check_plotly(explorer, verbose=False), False)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
