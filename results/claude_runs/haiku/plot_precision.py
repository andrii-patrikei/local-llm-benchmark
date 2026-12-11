"""Plots for the logistic-map MPFR benchmark.

Reads errors.csv and speed.csv (written by logistic.cpp) and writes:
  precision.html  interactive Plotly, two panels (error vs step, ns/step bars)
  precision.png   static matplotlib version of the same two panels (600 px wide)
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---- load errors.csv: language,bits,step,log10_abs_err ----
errors = defaultdict(lambda: {"step": [], "log10": []})
with open("errors.csv", newline="") as f:
    reader = csv.DictReader(f)
    print("errors.csv columns:", reader.fieldnames)
    for row in reader:
        key = int(row["bits"])
        errors[key]["step"].append(int(row["step"]))
        errors[key]["log10"].append(float(row["log10_abs_err"]))

# ---- load speed.csv: language,bits,N,seconds,ns_per_step ----
speed = []
with open("speed.csv", newline="") as f:
    reader = csv.DictReader(f)
    print("speed.csv columns:", reader.fieldnames)
    for row in reader:
        speed.append((int(row["bits"]), int(row["N"]), float(row["seconds"]),
                      float(row["ns_per_step"])))

bits_order = sorted(errors.keys())
label = {53: "double (53 bits)", 128: "MPFR 128 bits", 256: "MPFR 256 bits"}
colour = {53: "#1f77b4", 128: "#d62728", 256: "#2ca02c"}
speed_sorted = sorted(speed, key=lambda r: r[0])
for b, N, s, ns in speed_sorted:
    print(f"speed bits={b} N={N} seconds={s} ns/step={ns}")
print("error rows per run:", {b: len(errors[b]["step"]) for b in bits_order})

# ---- (1) Plotly HTML ----
fig = make_subplots(rows=1, cols=2, subplot_titles=(
    "Error vs step", "Time per step (log scale)"),
    column_widths=[0.6, 0.4])
for b in bits_order:
    e = errors[b]
    fig.add_trace(go.Scatter(
        x=e["step"], y=e["log10"], mode="lines", name=label[b],
        line=dict(color=colour[b]),
        customdata=[[b]] * len(e["step"]),
        hovertemplate=("bits=%{customdata[0]}<br>step=%{x}"
                       "<br>log10 |error|=%{y:.3f}<extra></extra>"),
    ), row=1, col=1)
fig.add_trace(go.Bar(
    x=[label[r[0]] for r in speed_sorted],
    y=[r[3] for r in speed_sorted],
    marker_color=[colour[r[0]] for r in speed_sorted],
    name="ns/step", showlegend=False,
    customdata=[[r[0], r[1]] for r in speed_sorted],
    hovertemplate=("bits=%{customdata[0]}<br>N=%{customdata[1]}"
                   "<br>ns/step=%{y:.2f}<extra></extra>"),
), row=1, col=2)
fig.update_xaxes(title_text="step", row=1, col=1)
fig.update_yaxes(title_text="log10 |x - reference|", row=1, col=1)
fig.update_yaxes(title_text="ns per step (log)", type="log", row=1, col=2)
fig.update_layout(title="Logistic map x(n+1)=4x(1-x), x(0)=0.1: precision and speed (C++)",
                  legend=dict(orientation="h", y=-0.25),
                  width=1100, height=520)
fig.write_html("precision.html", include_plotlyjs=True, full_html=True)
print("wrote precision.html")

# ---- (2) matplotlib PNG, 600 px wide ----
fig_m, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 7.0), dpi=100)
for b in bits_order:
    e = errors[b]
    ax1.plot(e["step"], e["log10"], color=colour[b], lw=1.2, label=label[b])
ax1.set_xlabel("step")
ax1.set_ylabel("log10 |x - reference|")
ax1.set_title("Error vs step")
ax1.set_xlim(0, 400)
ax1.grid(alpha=0.3)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8,
           frameon=False)

names = [label[r[0]] for r in speed_sorted]
ax2.bar(names, [r[3] for r in speed_sorted],
        color=[colour[r[0]] for r in speed_sorted])
ax2.set_yscale("log")
ax2.set_ylabel("ns per step (log)")
ax2.set_title("Time per step")
ax2.grid(alpha=0.3, axis="y")
for i, r in enumerate(speed_sorted):
    ax2.text(i, r[3] * 1.15, f"{r[3]:.1f}", ha="center", fontsize=8)
ax2.tick_params(axis="x", labelsize=8)
ax2.set_ylim(1, 1000)
fig_m.tight_layout()
fig_m.savefig("precision.png", dpi=100)
print("wrote precision.png")
