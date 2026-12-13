"""Plots from ALL rows in errors.csv / speed.csv: matplotlib PNG + Plotly HTML."""
import csv, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SENTINEL_FLOOR = -100.0   # errors.csv uses -999 for exactly-zero errors (log10 undefined)

# ---- load data ----
err = {}   # (lang, bits) -> list of (step, log10err)
with open("errors.csv") as f:
    for row in csv.DictReader(f):
        err.setdefault((row["language"], int(row["bits"])), []).append((int(row["step"]), float(row["log10_abs_err"])))
speed = []  # (lang, bits, N, seconds, ns_per_step)
with open("speed.csv") as f:
    for row in csv.DictReader(f):
        speed.append((row["language"], int(row["bits"]), int(row["N"]), float(row["seconds"]), float(row["ns_per_step"])))

keys = list(err.keys())
labels = [f"{lang} ({bits} bits)" for lang, bits in keys]
colors = {"Python-float": "#7f7f7f", "Python-gmpy2": "#1f77b4", "Python-mpmath": "#d62728"}
def color_of(lang, bits):
    base = colors[lang]
    if bits == 256:
        return base if lang != "Python-gmpy2" else "#2ca02c"
    return base
# explicit palette per config
palette = {
    ("Python-float", 53):   "#7f7f7f",
    ("Python-gmpy2", 128):  "#1f77b4",
    ("Python-gmpy2", 256):  "#2ca02c",
    ("Python-mpmath", 128): "#ff7f0e",
    ("Python-mpmath", 256): "#d62728",
}

# ---- matplotlib PNG ----
fig = plt.figure(figsize=(6, 7.2), dpi=100, constrained_layout=True)
ax1 = fig.add_subplot(2, 1, 1)
ax2 = fig.add_subplot(2, 1, 2)

for key in keys:
    lang, bits = key
    pts = [(s, e) for s, e in err[key] if e > SENTINEL_FLOOR]
    ls = "--" if lang == "Python-mpmath" else "-"
    lw = 1.4 if lang == "Python-mpmath" else 1.8
    ax1.plot([p[0] for p in pts], [p[1] for p in pts], lw=lw, ls=ls, color=palette[key], label=labels[keys.index(key)])
ax1.axhline(-6, color="k", ls=":" , lw=1, label="1e-6 threshold")
ax1.text(0.98, 0.03, "mpmath dashed: bit-identical to gmpy2 at each precision",
          transform=ax1.transAxes, ha="right", va="bottom", fontsize=7, color="0.3")
ax1.set_xlabel("step n")
ax1.set_ylabel(r"log$_{10}$ |x(n) - reference(n)|")
ax1.set_title("(a) accuracy vs 2048-bit reference")
ax1.set_xlim(-5, 405)

bar_labels = [f"{lang.split('-', 1)[1]}\n{bits} bits" for lang, bits, *_ in speed]
vals = [s[4] for s in speed]
bars = ax2.bar(range(len(speed)), vals, color=[palette[(s[0], s[1])] for s in speed])
ax2.set_yscale("log")
ax2.set_xticks(range(len(speed)))
ax2.set_xticklabels(bar_labels)
ax2.set_ylabel("ns per step")
ax2.set_title("(b) speed (best of 3 timed runs)")
for i, v in enumerate(vals):
    ax2.text(i, v * 1.15, f"{v:.1f}", ha="center", va="bottom", fontsize=8)

handles = [Patch(facecolor=palette[k], label=labels[i]) for i, k in enumerate(keys)]
handles.append(plt.Line2D([0], [0], color="k", ls=":", lw=1, label="1e-6 threshold"))
fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8)
fig.suptitle("Logistic map x(n+1)=4x(1-x), x(0)=0.1 — Python benchmarks", fontsize=11)

from llm_tools import check_figure
problems = check_figure(fig)
print("check_figure:", problems if problems else "OK")
fig.savefig("precision.png", bbox_inches="tight")
print("saved precision.png")

# ---- Plotly HTML ----
import plotly.graph_objects as go
from plotly.subplots import make_subplots

figp = make_subplots(rows=1, cols=2, subplot_titles=("(a) log10 |error| vs step", "(b) speed: ns per step"),
                     horizontal_spacing=0.10)
for i, key in enumerate(keys):
    lang, bits = key
    pts = [(s, e) for s, e in err[key] if e > SENTINEL_FLOOR]
    figp.add_trace(go.Scatter(
        x=[p[0] for p in pts], y=[p[1] for p in pts],
        mode="lines", name=labels[i],
        line=dict(color=palette[key], width=2,
                  dash="dash" if lang == "Python-mpmath" else "solid"),
        customdata=[[lang, bits, 10.0 ** p[1]] for p in pts],
        hovertemplate=("<b>" + labels[i] + "</b><br>step %{x}<br>"
                       + "log10|err| = %{y:.3f}<br>|err| = %{customdata[2]:.3e}<extra></extra>"),
    ), row=1, col=1)
figp.add_trace(go.Scatter(
    x=[0, 399], y=[-6, -6], mode="lines", name="1e-6 threshold",
    line=dict(color="black", dash="dash", width=1), hoverinfo="skip"), row=1, col=1)
figp.add_trace(go.Bar(
    x=bar_labels, y=vals,
    marker_color=[palette[(s[0], s[1])] for s in speed],
    customdata=[[s[0], s[1], s[2], s[3]] for s in speed],
    hovertemplate=("<b>%{x}</b><br>%{customdata[0]}, %{customdata[1]} bits"
                   "<br>N = %{customdata[2]:,}<br>time = %{customdata[3]:.3f} s"
                   "<br>ns/step = %{y:.1f}<extra></extra>"),
    name="ns/step"), row=1, col=2)
figp.update_yaxes(range=[-85, 2], title_text="log10 |error|", row=1, col=1)
figp.update_xaxes(title_text="step n", row=1, col=1)
figp.update_yaxes(type="log", title_text="ns per step", row=1, col=2)
figp.update_layout(height=480, width=1050, title_text="Logistic map x(n+1)=4x(1-x), x(0)=0.1 — Python benchmarks",
                   legend=dict(yanchor="top", y=0.99, xanchor="left", x=1.02))
figp.write_html("precision.html", include_plotlyjs=True)
print("saved precision.html")

from llm_tools import check_plotly
problems = check_plotly("precision.html")
print("check_plotly:", problems if problems else "OK")
