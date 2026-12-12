
"""Plots for the C++ MPFR logistic-map benchmark: precision.html + precision.png."""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

# ---------------- load data ----------------
err = defaultdict(lambda: ([], []))          # bits -> (steps, log10_abs_err)
with open("errors.csv") as f:
    r = csv.reader(f); next(r)
    for lang, bits, step, lg in r:
        assert lang == "C++"
        err[int(bits)][0].append(int(step))
        err[int(bits)][1].append(float(lg))
for b in err:
    order = sorted(range(len(err[b][0])), key=lambda i: err[b][0][i])
    err[b] = ([err[b][0][i] for i in order], [err[b][1][i] for i in order])

speed = {}                                   # bits -> ns_per_step
with open("speed.csv") as f:
    r = csv.reader(f); next(r)
    for lang, bits, N, secs, ns in r:
        assert lang == "C++"
        speed[int(bits)] = float(ns)

bits_list = sorted(err)                      # [53, 128, 256]
colors = {53: "#1f77b4", 128: "#ff7f0e", 256: "#2ca02c"}

# ---------------- (a) Plotly: log10|error| vs step ----------------
traces = []
for b in bits_list:
    steps, lgs = err[b]
    traces.append(go.Scatter(
        x=steps, y=lgs, mode="lines",
        name=f"{b} bits",
        line=dict(color=colors[b], width=2),
        customdata=[b] * len(steps),
        hovertemplate=("bits=%{customdata}<br>step=%{x}<br>"
                       "log10|err|=%{y:.3f}<br>|err|=10^%{y:.3g}<extra></extra>"),
    ))
fig1 = go.Figure(traces)
fig1.add_hline(y=-6, line=dict(color="gray", dash="dash"),
               annotation_text="1e-6 threshold")
fig1.update_layout(
    title="Logistic map x(n+1)=4x(n)(1-x(n)), x(0)=0.1 — error vs 2048-bit MPFR reference",
    xaxis_title="step n", yaxis_title="log10 |x(n) − reference(n)|",
    legend=dict(orientation="h", y=-0.25), margin=dict(t=80),
)

# ---------------- (b) Plotly: ns/step bar chart, log scale ----------------
fig2 = go.Figure(go.Bar(
    x=[str(b) for b in bits_list],
    y=[speed[b] for b in bits_list],
    marker_color=[colors[b] for b in bits_list],
    text=[f"{speed[b]:.2f}" for b in bits_list], textposition="outside",
    hovertemplate="bits=%{x}<br>ns/step=%{y:.3f}<extra></extra>",
))
fig2.update_layout(
    title="Speed of one logistic step (best of 3 timed runs)",
    xaxis_title="precision (bits)", yaxis_title="nanoseconds / step (log scale)",
    yaxis_type="log", margin=dict(t=80),
)

# ---------------- write precision.html (offline) ----------------
import json
js = get_plotlyjs()
ja = fig1.to_plotly_json()
jb = fig2.to_plotly_json()
html = (
    "<!DOCTYPE html>\n<html>\n<head>\n<meta charset=\"utf-8\">\n"
    "<title>C++ MPFR logistic map benchmark</title>\n"
    f"<script>{js}</script>\n"
    "<style>body{font-family:sans-serif;margin:12px;}"
    ".plot{max-width:900px;margin:0 auto 24px auto;}</style>\n"
    "</head>\n<body>\n"
    "<h1>Logistic map benchmark — C++ (double vs MPFR)</h1>\n"
    "<div id=\"errplot\" class=\"plot\"></div>\n"
    "<div id=\"speedplot\" class=\"plot\"></div>\n"
    "<script>\n"
    f"Plotly.newPlot(\"errplot\", {json.dumps(ja['data'])}, {json.dumps(ja['layout'])}, {{responsive:true}});\n"
    f"Plotly.newPlot(\"speedplot\", {json.dumps(jb['data'])}, {json.dumps(jb['layout'])}, {{responsive:true}});\n"
    "</script>\n</body>\n</html>\n"
)
with open("precision.html", "w") as f:
    f.write(html)
print("precision.html written")

# ---------------- matplotlib PNG (<= 600 px wide) ----------------
fig = plt.figure(figsize=(10, 3.4), dpi=60, constrained_layout=True)
ax1 = fig.add_subplot(1, 2, 1)
ax2 = fig.add_subplot(1, 2, 2)
for b in bits_list:
    steps, lgs = err[b]
    ax1.plot(steps, lgs, color=colors[b], lw=1.6, label=f"{b} bits")
ax1.axhline(-6, color="gray", ls="--", lw=1)
ax1.set_xlabel("step n")
ax1.set_ylabel("log10 |x(n) - reference(n)|")
ax1.set_title("(a) accuracy vs 2048-bit reference")
ax1.set_xlim(0, 400)

bars = ax2.bar([str(b) for b in bits_list], [speed[b] for b in bits_list],
               color=[colors[b] for b in bits_list])
ax2.set_yscale("log")
ax2.set_xlabel("precision (bits)")
ax2.set_ylabel("ns / step (log scale)")
ax2.set_title("(b) speed (best of 3)")
for rect, b in zip(bars, bits_list):
    ax2.annotate(f"{speed[b]:.2f}", (rect.get_x() + rect.get_width() / 2, speed[b]),
                 ha="center", va="bottom", fontsize=8)

handles, _ = ax1.get_legend_handles_labels()
fig.legend(handles, [f"{b} bits" for b in bits_list],
           loc="outside lower center", ncol=3, frameon=False)
ax1.legend().remove()   # drop the in-axes legend, keep the outside one
from llm_tools import check_figure
problems = check_figure(fig)
print("check_figure:", problems)
fig.savefig("precision.png")
print("precision.png written")
