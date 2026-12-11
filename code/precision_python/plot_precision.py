"""Plots from errors.csv / speed.csv (all rows, every language present).

(a) log10|error| vs step  -> line per language+precision, hover: lang, bits, step, error
(b) ns/step per language+precision, log scale -> bar chart
Output: precision.html (Plotly, offline) and precision.png (matplotlib, <=600px wide).
"""
import csv
from collections import defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- read CSVs ----------
err = defaultdict(list)
with open("errors.csv") as f:
    for lang, bits, step, lg in list(csv.reader(f))[1:]:
        err[(lang, int(bits))].append((int(step), float(lg)))
for k in err:
    err[k].sort()

speed = []  # (lang, bits, N, ns)
with open("speed.csv") as f:
    for lang, bits, N, sec, ns in list(csv.reader(f))[1:]:
        speed.append((lang, int(bits), int(N), float(ns)))

order = [(l, b) for l, b, _, _ in speed]          # canonical order/colors
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
          "#17becf", "#e377c2", "#7f7f7f"]

def err_str(y):
    return "0 (exact)" if y <= -900 else f"{10**y:.2e}"

# ---------- (interactive) Plotly ----------
fig = make_subplots(rows=2, cols=1, vertical_spacing=0.10,
                    subplot_titles=("Accuracy: log10 |x(n) - reference(n)| vs step",
                                    "Speed: nanoseconds per step (log scale)"))
for i, (lang, bits) in enumerate(order):
    pts = err[(lang, bits)]
    fig.add_trace(go.Scatter(
        x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines",
        name=f"{lang} ({bits} bits)",
        line=dict(color=colors[i % len(colors)], width=2,
                  dash="dash" if "mpmath" in lang else "solid"),
        customdata=[[lang, bits, x, err_str(y)] for x, y in pts],
        hovertemplate="<b>%{customdata[0]}</b> &middot; %{customdata[1]} bits<br>"
                      "step %{customdata[2]}: |err| = %{customdata[3]} "
                      "(log10 = %{y:.2f})<extra></extra>"), row=1, col=1)

fig.add_trace(go.Bar(
    x=[f"{l.replace('Python-','')}<br>{b}b" for l, b, _, _ in speed],
    y=[ns for _, _, _, ns in speed],
    customdata=[[l, b, N, ns] for l, b, N, ns in speed],
    marker_color=[colors[i % len(colors)] for i in range(len(speed))],
    hovertemplate="<b>%{customdata[0]}</b> &middot; %{customdata[1]} bits<br>"
                  "%{customdata[3]:.1f} ns/step &middot; N=%{customdata[2]:,}<extra></extra>"),
    row=2, col=1)

fig.update_xaxes(domain=[0, 0.72], title_text="step n", row=1, col=1)
fig.update_xaxes(domain=[0, 0.72], title_text="language (bits)", row=2, col=1)
fig.update_yaxes(title_text="log10 |error|", range=[-85, 2], row=1, col=1)
fig.update_yaxes(title_text="ns / step", type="log", row=2, col=1)
fig.update_layout(width=1000, height=760, hovermode="closest",
                  legend=dict(x=0.75, y=1.0, xanchor="left", yanchor="top"))
fig.write_html("precision.html", include_plotlyjs=True)

# ---------- (static) matplotlib PNG ----------
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 8.0), dpi=80)   # 600 x 640 px
fig2.subplots_adjust(left=0.13, right=0.70, top=0.90, bottom=0.08, hspace=0.55)

for i, (lang, bits) in enumerate(order):
    pts = err[(lang, bits)]
    # gmpy2 and mpmath trajectories are bitwise identical -> curves overlap;
    # draw mpmath dashed on top so both stay visible.
    ax1.plot([p[0] for p in pts], [p[1] for p in pts],
             label=f"{lang.replace('Python-', '')} ({bits}b)",
             color=colors[i % len(colors)], lw=1.6,
             ls=(0, (4, 3)) if "mpmath" in lang else "-",
             zorder=3 if "mpmath" in lang else 2)
ax1.set_title("Accuracy vs 2048-bit reference", fontsize=11)
ax1.set_xlabel("step n")
ax1.set_ylabel("log10 |x(n) - reference(n)|")
ax1.set_ylim(-85, 2)
ax1.grid(alpha=0.3)
ax1.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9, frameon=False)
ax1.text(150, -55, "gmpy2 = mpmath bitwise identical:\ncurves overlap; mpmath dashed on top",
         fontsize=8, color="0.35", va="top")

xs = range(len(speed))
vals = [ns for _, _, _, ns in speed]
ax2.bar(xs, vals, color=[colors[i % len(colors)] for i in range(len(speed))])
ax2.set_yscale("log")
ax2.set_ylim(5, 5000)
ax2.set_title("Speed (lower is better)", fontsize=11)
ax2.set_xlabel("language (bits)")
ax2.set_ylabel("ns / step")
ax2.set_xticks(list(xs))
ax2.set_xticklabels([f"{l.replace('Python-', '')}\n{b}b" for l, b, _, _ in speed])
for i, v in enumerate(vals):
    ax2.text(i, v * 1.3, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
ax2.grid(axis="y", which="major", alpha=0.3)

fig2.savefig("precision.png")
print("wrote precision.html and precision.png")
