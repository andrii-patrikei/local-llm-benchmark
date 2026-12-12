# plot_precision.py -- read errors.csv and speed.csv (language=C++), write:
#   precision.html : interactive Plotly figure (offline, include_plotlyjs=True)
#   precision.png  : static matplotlib figure, 600 px wide (2 panels)
import csv
from collections import defaultdict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- load data ----------------
err = defaultdict(lambda: ([], []))          # bits -> (steps, log10_abs_err)
with open("errors.csv") as f:
    r = csv.reader(f)
    assert next(r) == ["language", "bits", "step", "log10_abs_err"]
    for lang, bits, step, e in r:
        assert lang == "C++", lang
        err[int(bits)][0].append(int(step))
        err[int(bits)][1].append(float(e))

speed = {}                                    # bits -> ns_per_step
with open("speed.csv") as f:
    r = csv.reader(f)
    assert next(r) == ["language", "bits", "N", "seconds", "ns_per_step"]
    for lang, bits, N, sec, ns in r:
        assert lang == "C++", lang
        speed[int(bits)] = float(ns)

bits_list = sorted(err)
labels = {53: "53 bits (double)", 128: "128 bits (MPFR)", 256: "256 bits (MPFR)"}
colors = {53: "#d62728", 128: "#1f77b4", 256: "#2ca02c"}  # tab10 palette, valid in Plotly and matplotlib

# ---------------- Plotly: precision.html (offline) ----------------
fig = make_subplots(
    rows=2, cols=1,
    subplot_titles=("(a) log10 |x(n) - reference(n)| vs step  (2048-bit reference)",
                    "(b) Speed: nanoseconds per logistic-map step"),
)
for b in bits_list:
    steps, errs = err[b]
    fig.add_trace(go.Scatter(
        x=steps, y=errs, mode="lines", name=labels[b],
        customdata=[[b, e] for e in errs],
        hovertemplate=("bits: %{customdata[0]}<br>step: %{x}<br>"
                       "error: %{customdata[1]:.4e}<extra></extra>"),
    ), row=1, col=1)
fig.add_hline(y=-6, line_dash="dash", line_color="gray", row=1, col=1,
              annotation_text="log10(1e-6) = -6", annotation_position="bottom right",
              annotation_font_size=11)
bb = sorted(speed)
fig.add_trace(go.Bar(
    x=[str(b) for b in bb], y=[speed[b] for b in bb], name="ns/step",
    marker_color=[colors[b] for b in bb],
    text=[f"{speed[b]:.2f}" for b in bb], textposition="outside",
    hovertemplate="bits: %{x}<br>ns/step: %{y:.3f}<extra></extra>"),
    row=2, col=1)
fig.update_xaxes(title_text="step n", row=1, col=1, range=[0, 405])
fig.update_yaxes(title_text="log10 |error|", row=1, col=1)
fig.update_xaxes(title_text="precision (bits)", row=2, col=1)
fig.update_yaxes(title_text="ns per step (log scale)", type="log", row=2, col=1)
fig.update_layout(
    template="plotly_white", width=720, height=780,
    title_text="Logistic map x(n+1) = 4x(n)(1-x(n)), x(0) = 0.1 -- accuracy and speed (C++/MPFR)",
    legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.09, yanchor="top"),
    margin=dict(l=70, r=40, t=90, b=110),
)
fig.write_html("precision.html", include_plotlyjs=True)

# ---------------- matplotlib: precision.png (600 px wide) ----------------
plt.rcParams.update({"font.size": 9})
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 7), dpi=100, constrained_layout=True)
for b in bits_list:
    steps, errs = err[b]
    ax1.plot(steps, errs, lw=1.2, color=colors[b], label=labels[b])
ax1.axhline(-6, color="gray", ls="--", lw=1)
ax1.text(3, -6.0, " log10(1e-6) = -6", color="gray", fontsize=8, va="bottom")
ax1.set_xlim(0, 405)
ax1.set_xlabel("step n")
ax1.set_ylabel("log10 |x(n) - reference(n)|")
ax1.set_title("(a) Error growth vs 2048-bit reference (400 steps)")
ax1.legend(loc="lower right", fontsize=8)   # empty region: no data there

vals = [speed[b] for b in bb]
bars = ax2.bar([str(b) for b in bb], vals, color=[colors[b] for b in bb])
ax2.set_yscale("log")
ax2.set_xlabel("precision (bits)")
ax2.set_ylabel("ns per step (log scale)")
ax2.set_title("(b) Speed: nanoseconds per logistic-map step")
for rect, v in zip(bars, vals):
    ax2.text(rect.get_x() + rect.get_width() / 2, v * 1.2, f"{v:.2f}",
             ha="center", fontsize=8)
fig2.savefig("precision.png")

import os
print("precision.html:", os.path.getsize("precision.html"), "bytes")
print("precision.png :", os.path.getsize("precision.png"), "bytes")
