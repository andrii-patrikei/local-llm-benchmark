#!/usr/bin/env python3
"""Plots for the high-precision logistic-map benchmark (all rows in the CSVs)."""
import csv
from collections import OrderedDict

import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- read CSVs ----------------
err_groups = OrderedDict()          # (language, bits) -> (steps, log10err)
with open("errors.csv") as f:
    for r in csv.DictReader(f):
        key = (r["language"], int(r["bits"]))
        err_groups.setdefault(key, ([], []))
        err_groups[key][0].append(int(r["step"]))
        err_groups[key][1].append(float(r["log10_abs_err"]))
for k in err_groups:                # sort steps within each group
    order = sorted(range(len(err_groups[k][0])), key=lambda i: err_groups[k][0][i])
    err_groups[k] = ([err_groups[k][0][i] for i in order],
                     [err_groups[k][1][i] for i in order])

speed_groups = OrderedDict()        # language -> (bits list, ns_per_step list, N list)
with open("speed.csv") as f:
    for r in csv.DictReader(f):
        lang = r["language"]
        speed_groups.setdefault(lang, ([], [], []))
        speed_groups[lang][0].append(int(r["bits"]))
        speed_groups[lang][1].append(float(r["ns_per_step"]))
        speed_groups[lang][2].append(int(float(r["N"])))

keys = list(err_groups.keys())
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
color_of = {k: colors[i % len(colors)] for i, k in enumerate(keys)}

# ---------------- Plotly: interactive HTML ----------------
fig1 = go.Figure()
for (lang, bits), (steps, errs) in err_groups.items():
    fig1.add_trace(go.Scatter(
        x=steps, y=errs, mode="lines",
        name=f"{lang}, {bits} bits",
        line=dict(color=color_of[(lang, bits)], width=2),
        customdata=[[lang, bits] * len(steps)],
        hovertemplate=("language=%{customdata[0]}<br>bits=%{customdata[1]}"
                       "<br>step=%{x}<br>log10|err|=%{y:.4f}<extra></extra>")))
fig1.update_layout(
    title="Logistic map accuracy vs 2048-bit reference (R)",
    xaxis_title="step n", yaxis_title="log10 |x(n) - reference(n)|",
    legend=dict(orientation="h", y=1.06, x=0.5, xanchor="center"),
    width=720, height=460, hovermode="closest")

fig2 = go.Figure()
for lang, (bits, ns, Ns) in speed_groups.items():
    fig2.add_trace(go.Bar(
        x=[str(b) for b in bits], y=ns, name=lang,
        marker_color=colors[0],
        customdata=[Ns],
        texttemplate="%{y:.3g}",
        hovertemplate=(f"language={lang}<br>bits=%{{x}}<br>N=%{{customdata[0]}}"
                       "<br>ns/step=%{y:.4g}<extra></extra>")))
fig2.update_layout(
    title="Speed: nanoseconds per step (log scale)",
    xaxis_title="bits", yaxis_title="ns per step",
    legend=dict(orientation="h", y=1.06, x=0.5, xanchor="center"),
    width=720, height=420)

div1 = fig1.to_html(include_plotlyjs=True, full_html=False, config={"responsive": True})
div2 = fig2.to_html(include_plotlyjs=False, full_html=False, config={"responsive": True})
html = ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>High-precision logistic map benchmark</title></head><body>"
        "<h2>Logistic map x(n+1)=4x(n)(1-x(n)), x(0)=0.1 &mdash; benchmark in R</h2>"
        + div1 + div2 + "</body></html>")
with open("precision.html", "w") as f:
    f.write(html)
print("precision.html written, bytes:", len(html))

# ---------------- matplotlib: static PNG (<= ~600 px wide) ----------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6.4), dpi=100)
fig.subplots_adjust(left=0.13, right=0.97, top=0.90, bottom=0.17, hspace=0.55)

finite = []
for (lang, bits), (steps, errs) in err_groups.items():
    ax1.plot(steps, errs, color=color_of[(lang, bits)], lw=1.8,
             label=f"{lang}, {bits} bits")
    finite += [e for e in errs if e == e and abs(e) != float("inf")]
lo, hi = min(finite), max(finite)
ax1.set_ylim(lo - 3, hi + 3)
ax1.set_xlim(-5, max(steps) + 5)
ax1.set_xlabel("step n")
ax1.set_ylabel("log10 |x(n) - reference(n)|")
ax1.set_title("Accuracy vs 2048-bit reference (R)", fontsize=11)
ax1.grid(alpha=0.3)

all_bits, all_ns, langs = [], [], []
for lang, (bits, ns, _) in speed_groups.items():
    all_bits += [str(b) for b in bits]; all_ns += ns; langs += [lang] * len(bits)
xpos = list(range(len(all_bits)))
bars = ax2.bar(xpos, all_ns, color=[color_of[("R", int(b))] if len(speed_groups) == 1
                                    else colors[0] for b in all_bits], width=0.6)
ax2.set_yscale("log")
ax2.set_xticks(xpos, all_bits)
ax2.set_xlabel("bits")
ax2.set_ylabel("ns per step")
ax2.set_title("Speed (log scale)", fontsize=11)
ax2.grid(alpha=0.3, which="both")
ax2.bar_label(bars, labels=[f"{v:.3g}" for v in all_ns], padding=3, fontsize=8)
ax2.set_ylim(min(all_ns) / 3, max(all_ns) * 3)

handles = [plt.Line2D([], [], color=color_of[k], lw=2, label=f"{k[0]}, {k[1]} bits")
           for k in keys]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
           ncol=max(1, len(handles)), frameon=False, fontsize=9)
fig.savefig("precision.png")
print("precision.png written: 600 x 640 px")
