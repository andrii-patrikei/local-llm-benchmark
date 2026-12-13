import csv, math
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure, check_plotly

# ---------- load CSVs ----------
runs = {}   # (lang,bits) -> (steps, log10errs, rawerrs)
with open("errors.csv", newline="") as f:
    for r in csv.DictReader(f):
        key = (r["language"], int(r["bits"]))
        steps, l10, raw = runs.setdefault(key, ([], [], []))
        steps.append(int(r["step"]))
        v = float(r["log10_abs_err"])
        l10.append(v)
        raw.append(10.0 ** v if math.isfinite(v) else float("nan"))

speed = []  # (lang, bits, N, seconds, ns)
with open("speed.csv", newline="") as f:
    for r in csv.DictReader(f):
        speed.append((r["language"], int(r["bits"]), int(r["N"]),
                      float(r["seconds"]), float(r["ns_per_step"])))

LANG_COLOR = {"Python-float": "#777777", "Python-gmpy2": "#1f77b4", "Python-mpmath": "#ff7f0e"}
BITS_DASH  = {128: "solid", 256: "dash", 53: "dot"}    # plotly names
MPL_DASH   = {128: "-",     256: "--",   53: ":"}       # matplotlib names
order_a = [("Python-float",53), ("Python-gmpy2",128), ("Python-gmpy2",256),
           ("Python-mpmath",128), ("Python-mpmath",256)]

# ---------- Plotly HTML ----------
fig = make_subplots(rows=1, cols=2,
                    subplot_titles=("(a) log10 |error| vs step",
                                    "(b) speed: ns per step (log scale)"),
                    horizontal_spacing=0.10)
for key in order_a:
    lang, bits = key
    steps, l10, raw = runs[key]
    ok = [(s, y, e) for s, y, e in zip(steps, l10, raw) if math.isfinite(y)]
    fig.add_trace(go.Scatter(
        x=[p[0] for p in ok], y=[p[1] for p in ok], mode="lines",
        name=f"{lang} ({bits} bits)",
        line=dict(color=LANG_COLOR[lang], dash=BITS_DASH[bits], width=2),
        customdata=np.array([[lang, bits, p[2]] for p in ok]),
        hovertemplate=("<b>%{customdata[0]}</b>, %{customdata[1]} bits<br>"
                       "step %{x}<br>error %{customdata[2]:.3e}<br>"
                       "log10|err| %{y:.2f}<extra></extra>"),
    ), row=1, col=1)
fig.add_trace(go.Scatter(x=[0, 399], y=[-6, -6], mode="lines",
                         name="1e-6 threshold",
                         line=dict(color="gray", dash="dot"),
                         hoverinfo="skip"), row=1, col=1)

for lang in ["Python-gmpy2", "Python-mpmath"]:
    rows = [s for s in speed if s[0] == lang]
    fig.add_trace(go.Bar(
        x=[f"{lang.split('-')[1]} {b}" for _, b, _, _, _ in rows],
        y=[ns for _, _, _, _, ns in rows],
        name=lang, marker_color=LANG_COLOR[lang],
        customdata=np.array([[n, sec] for _, _, n, sec, _ in rows]),
        text=[f"{ns:.0f}" for _, _, _, _, ns in rows], textposition="outside",
        hovertemplate=("<b>%{x}</b><br>N=%{customdata[0]:,d}<br>"
                       "best=%{customdata[1]:.2f}s<br>ns/step %{y:.1f}<extra></extra>"),
    ), row=1, col=2)
fig.update_yaxes(type="log", row=1, col=2)
fig.update_layout(width=1000, height=480, legend=dict(orientation="h",
                  y=-0.15, x=0.5, xanchor="center"), margin=dict(b=110))
pio.write_html(fig, "precision.html", include_plotlyjs=True)
probs = check_plotly("precision.html")
print("check_plotly:", probs if probs else "OK")

# ---------- matplotlib PNG ----------
plt.rcParams.update({"font.size": 8})
fig2, axes = plt.subplots(1, 2, figsize=(6, 3.4), constrained_layout=True)
ax = axes[0]
for key in order_a:
    lang, bits = key
    steps, l10, _ = runs[key]
    xs = [s for s, y in zip(steps, l10) if math.isfinite(y)]
    ys = [y for y in l10 if math.isfinite(y)]
    lw = 0.7 if lang == "Python-mpmath" else 1.3   # thin: gmpy2 curves coincide with mpmath
    note = " = gmpy2" if lang == "Python-mpmath" else ""
    ax.plot(xs, ys, color=LANG_COLOR[lang], ls=MPL_DASH[bits], lw=lw,
            label=f"{lang.split('-')[1]} ({bits}b){note}")
ax.plot([0, 399], [-6, -6], color="gray", ls=":", lw=1, label="1e-6 threshold")
ax.set_xlabel("step n"); ax.set_ylabel(r"log$_{10}$ |x(n) $-$ x$_{ref}$(n)")
ax.set_title("(a) accuracy"); ax.set_xlim(0, 399)
fig2.legend(loc="outside lower center", ncol=3, frameon=False, fontsize=7)

ax = axes[1]
labels, vals, colors = [], [], []
for lang in ["Python-gmpy2", "Python-mpmath"]:
    for _, b, _, _, ns in [s for s in speed if s[0] == lang]:
        labels.append(f"{lang.split('-')[1]}-{b}b"); vals.append(ns)
        colors.append(LANG_COLOR[lang])
ax.bar(range(len(vals)), vals, color=colors)
for i, v in enumerate(vals):
    ax.text(i, v * 1.15, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
ax.set_yscale("log"); ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=90, ha="center", va="top", fontsize=7)
ax.set_ylim(100, 3000)  # headroom so bar labels stay below the title
ax.set_ylabel("ns / step"); ax.set_title("(b) speed")
probs = check_figure(fig2)
print("check_figure:", probs if probs else "OK")
fig2.savefig("precision.png", dpi=100)
print("saved precision.html, precision.png")
