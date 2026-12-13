import csv
from collections import defaultdict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- load data ----------
errs = defaultdict(list)   # (lang,bits) -> [(step, log10err)]
with open("errors.csv") as f:
    for row in csv.DictReader(f):
        errs[(row["language"], int(row["bits"]))].append((int(row["step"]), float(row["log10_abs_err"])))

speed = []   # (lang, bits, N, ns)
with open("speed.csv") as f:
    for row in csv.DictReader(f):
        speed.append((row["language"], int(row["bits"]), int(row["N"]), float(row["ns_per_step"])))

COLORS = {
    ("Python-float", 53):   "#d62728",
    ("Python-gmpy2", 128):  "#1f77b4",
    ("Python-gmpy2", 256):  "#17becf",
    ("Python-mpmath", 128): "#ff7f0e",
    ("Python-mpmath", 256): "#9467bd",
}
ORDER = [("Python-float", 53), ("Python-gmpy2", 128), ("Python-gmpy2", 256),
         ("Python-mpmath", 128), ("Python-mpmath", 256)]

# ---------- Plotly HTML ----------
fig = make_subplots(rows=2, cols=1, subplot_titles=("log10 |error| vs step", "speed: ns per step (log scale)"),
                    vertical_spacing=0.08)
for key in ORDER:
    lang, bits = key
    pts = sorted(errs[key])
    steps = [p[0] for p in pts]
    loge = [p[1] for p in pts]
    actual = [10.0 ** e for e in loge]
    fig.add_trace(go.Scatter(
        x=steps, y=loge, mode="lines", name=f"{lang} @ {bits} bits",
        line=dict(color=COLORS[key], width=2),
        customdata=[[lang, bits, s, a] for s, a in zip(steps, actual)],
        hovertemplate=("language: %{customdata[0]}<br>bits: %{customdata[1]}<br>"
                       "step: %{x}<br>log10|error|: %{y:.3f}<br>error: %{customdata[3]:.3e}<extra></extra>"),
    ), row=1, col=1)

labels = [f"{l.replace('Python-','')}<br>{b} bits" for (l, b, _, _) in speed]
vals = [s[3] for s in speed]
fig.add_trace(go.Bar(
    x=labels, y=vals, name="ns/step",
    marker_color=[COLORS[(s[0], s[1])] for s in speed],
    customdata=[[s[0], s[1], s[2]] for s in speed],
    hovertemplate=("language: %{customdata[0]}<br>bits: %{customdata[1]}<br>"
                   "N: %{customdata[2]}<br>ns/step: %{y:.1f}<extra></extra>"),
), row=2, col=1)

fig.update_yaxes(type="log", row=2, col=1, title_text="ns per step")
fig.update_xaxes(title_text="step", row=1, col=1)
fig.update_yaxes(title_text="log10 |x(n) - reference(n)|", row=1, col=1)
fig.update_layout(title="Logistic map x(n+1)=4x(1-x), x(0)=0.1 — precision benchmark",
                  height=820, width=650, template="plotly_white",
                  legend=dict(orientation="h", y=-0.18))
fig.write_html("precision.html", include_plotlyjs=True)
print("precision.html written")

# ---------- matplotlib PNG ----------
plt.rcParams.update({"font.size": 9})
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 7.2), constrained_layout=True)
fig2.subplots_adjust(top=0.90)

for key in ORDER:
    lang, bits = key
    pts = sorted(errs[key])
    ax1.plot([p[0] for p in pts], [p[1] for p in pts],
             color=COLORS[key], lw=1.6, label=f"{lang} @ {bits} bits")
ax1.set_xlabel("step n")
ax1.set_ylabel(r"log$_{10}$ |x(n) - reference(n)|")
ax1.set_title("(a) error growth vs step")
ax1.grid(alpha=0.3)

xpos = range(len(speed))
bars = ax2.bar(xpos, vals, color=[COLORS[(s[0], s[1])] for s in speed], edgecolor="black", lw=0.5)
ax2.set_yscale("log")
ax2.set_xticks(list(xpos))
ax2.set_xticklabels([f"{l.replace('Python-','')}\n{b} bits" for (l, b, _, _) in speed], fontsize=8)
ax2.set_ylabel("ns per step")
ax2.set_title("(b) speed (best of 3 runs)")
for b, s in zip(bars, speed):
    ax2.annotate(f"{s[3]:.0f}", (b.get_x() + b.get_width()/2, s[3]),
                 ha="center", va="bottom", fontsize=7)
ax2.grid(axis="y", alpha=0.3)

fig2.legend(loc="outside lower center", fontsize=8, ncol=2)
from llm_tools import check_figure
problems = check_figure(fig2)
print("check_figure problems:", problems)
fig2.savefig("precision.png", dpi=100)
print("precision.png written (600 px wide)")
