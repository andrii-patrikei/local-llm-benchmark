"""Plots for the logistic-map precision benchmark.

Inputs (made by logistic_mpfr.cpp, long format, one row per value):
  errors.csv : language,bits,step,log10_abs_err   (-Inf would mean an exact match)
  speed.csv  : language,bits,N,seconds,ns_per_step
  accuracy.csv: language,bits,first_bad_step
Outputs: precision.html (Plotly, offline) and precision.png (matplotlib, 600 px wide).
Rows are grouped by (language, bits) so R / Python rows can be appended later.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed order


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


err_rows, speed_rows, acc_rows = read("errors.csv"), read("speed.csv"), read("accuracy.csv")
print("errors.csv columns:", list(err_rows[0].keys()))
print("speed.csv columns :", list(speed_rows[0].keys()))

# Series keyed by (language, bits), in order of first appearance.
keys = list(dict.fromkeys((r["language"], int(r["bits"])) for r in err_rows))
series = {}
for k in keys:
    rr = [r for r in err_rows if (r["language"], int(r["bits"])) == k]
    step = np.array([int(r["step"]) for r in rr])
    le = np.array([float(r["log10_abs_err"]) for r in rr])  # float("-Inf") -> -inf
    le[~np.isfinite(le)] = np.nan
    series[k] = (step, le)
    print(f"{k}: step.shape={step.shape}, log10_abs_err.shape={le.shape}, "
          f"range {np.nanmin(le):.1f}..{np.nanmax(le):.1f}")
first_bad = {(r["language"], int(r["bits"])): int(r["first_bad_step"]) for r in acc_rows}

sp_keys = [(r["language"], int(r["bits"])) for r in speed_rows]
ns = np.array([float(r["ns_per_step"]) for r in speed_rows])
print("ns_per_step:", dict(zip(sp_keys, ns.round(2))))


def label(k):
    lang, bits = k
    name = "double" if bits == 53 else "MPFR"
    return f"{lang} {bits}-bit ({name})"


color_of = {k: COLORS[i % len(COLORS)] for i, k in enumerate(dict.fromkeys(keys + sp_keys))}

# ---------------- Plotly ----------------
fig = make_subplots(rows=2, cols=1, vertical_spacing=0.16,
                    subplot_titles=("(a) log10 |x(n) - reference(n)| vs step",
                                    "(b) Time per step (log scale)"))
for k in keys:
    step, le = series[k]
    fig.add_trace(go.Scatter(
        x=step, y=le, mode="lines", name=label(k), line=dict(color=color_of[k], width=2),
        customdata=np.column_stack([np.full(step.shape, k[1]), 10.0 ** le]),
        hovertemplate=("bits=%{customdata[0]}<br>step=%{x}<br>|error|=%{customdata[1]:.3e}"
                       "<br>log10=%{y:.2f}<extra>" + k[0] + "</extra>")), row=1, col=1)
fig.add_hline(y=-6, line=dict(color="#888", dash="dash", width=1), row=1, col=1,
              annotation_text="1e-6 threshold", annotation_position="top left")
fig.add_trace(go.Bar(
    x=[label(k) for k in sp_keys], y=ns, marker_color=[color_of[k] for k in sp_keys],
    text=[f"{v:.1f} ns" for v in ns], textposition="outside", showlegend=False,
    customdata=np.array([[k[1], r["N"]] for k, r in zip(sp_keys, speed_rows)]),
    hovertemplate="bits=%{customdata[0]}<br>ns/step=%{y:.2f}<br>N=%{customdata[1]}<extra></extra>"),
    row=2, col=1)
fig.update_xaxes(title_text="step n", row=1, col=1)
fig.update_yaxes(title_text="log10 |error|", row=1, col=1)
fig.update_yaxes(title_text="ns per step", type="log", row=2, col=1,
                 range=[np.log10(ns.min()) - 0.5, np.log10(ns.max()) + 0.6])
fig.update_layout(height=820, width=900, template="plotly_white",
                  title="Logistic map x(n+1)=4x(n)(1-x(n)), x(0)=0.1: accuracy and speed",
                  legend=dict(orientation="h", y=1.08, x=0, yanchor="bottom"),
                  margin=dict(t=130))
fig.write_html("precision.html", include_plotlyjs=True)

# ---------------- matplotlib (600 px wide) ----------------
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6.6), dpi=100,
                                gridspec_kw=dict(height_ratios=[1.25, 1]))
for k in keys:
    step, le = series[k]
    ax1.plot(step, le, color=color_of[k], lw=1.6, label=f"{label(k)}, >1e-6 at step {first_bad[k]}")
ax1.axhline(-6, color="#888", ls="--", lw=1)
ax1.text(2, -5.2, "1e-6", color="#555", fontsize=8)
ax1.set_xlim(0, 400)
ax1.set_xlabel("step n")
ax1.set_ylabel("log10 |error|")
ax1.set_title("(a) Error vs 2048-bit reference", fontsize=10)
ax1.grid(alpha=0.25)
ax1.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=1, frameon=False)

xpos = np.arange(len(sp_keys))
bars = ax2.bar(xpos, ns, color=[color_of[k] for k in sp_keys], width=0.55)
ax2.set_yscale("log")
ax2.set_ylim(ns.min() / 3, ns.max() * 4)
for b, v in zip(bars, ns):
    ax2.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.1f} ns", ha="center", fontsize=8)
ax2.set_xticks(xpos, [label(k) for k in sp_keys], fontsize=8)
ax2.set_ylabel("ns per step (log)")
ax2.set_title("(b) Speed", fontsize=10)
ax2.grid(alpha=0.25, axis="y")
fig2.tight_layout()
fig2.savefig("precision.png")
print("saved precision.html, precision.png", fig2.get_size_inches() * fig2.dpi)
