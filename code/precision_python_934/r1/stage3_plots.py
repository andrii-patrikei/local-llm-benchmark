"""Stage 3: precision.html (Plotly, offline) + precision.png (matplotlib, ~600px)."""
import csv
import plotly
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure, check_plotly

# ---- load ALL rows from the CSVs ----
err = {}   # (lang,bits) -> (steps, log10errs)
with open("errors.csv") as f:
    for r in csv.DictReader(f):
        err.setdefault((r["language"], int(r["bits"])), ([], []))[0].append(int(r["step"]))
        err[(r["language"], int(r["bits"]))][1].append(float(r["log10_abs_err"]))
speed = []  # (lang, bits, ns)
with open("speed.csv") as f:
    for r in csv.DictReader(f):
        speed.append((r["language"], int(r["bits"]), float(r["ns_per_step"])))

keys = sorted(err, key=lambda k: (k[0], k[1]))
colors = {"Python-float": "#555555", "Python-gmpy2": "#1f77b4", "Python-mpmath": "#d62728"}
def col(lang):
    return colors.get(lang, "#2ca02c")
styles_pl = {53: "dot", 128: "solid", 256: "dash"}    # plotly dash names
styles_mpl = {53: ":", 128: "-", 256: "--"}           # matplotlib line styles

# ---- (a) Plotly line: log10|error| vs step ----
fig_a = go.Figure()
for lang, bits in keys:
    steps, errs = err[(lang, bits)]
    fig_a.add_trace(go.Scatter(
        x=steps, y=errs, mode="lines",
        name=f"{lang} ({bits} bits)",
        line=dict(color=col(lang), dash=styles_pl.get(bits, "solid"), width=2),
        customdata=[[lang, bits, s, e] for s, e in zip(steps, errs)],
        hovertemplate=("language=%{customdata[0]}<br>bits=%{customdata[1]}"
                       "<br>step=%{customdata[2]}<br>log10|error|=%{customdata[3]}"
                       "<extra></extra>")))
fig_a.update_layout(title="Logistic map x'=4x(1-x), x0=0.1: error vs 2048-bit reference",
                    xaxis_title="step", yaxis_title="log10 |x(n) - reference(n)|",
                    template="plotly_white", legend=dict(x=0, y=-0.25, orientation="h"))

# ---- (b) Plotly bar: ns/step, log scale ----
labels = [f"{l.replace('Python-','')}\n({b})" for l, b, _ in speed]
vals = [v for _, _, v in speed]
fig_b = go.Figure(go.Bar(
    x=labels, y=vals,
    marker_color=[col(l) for l, _, _ in speed],
    customdata=[[l, b, v] for (l, b, v) in speed],
    hovertemplate=("language=%{customdata[0]}<br>bits=%{customdata[1]}"
                   "<br>ns/step=%{customdata[2]:.1f}<extra></extra>")))
fig_b.update_layout(title="Speed: nanoseconds per step (best of 3)",
                    yaxis_title="ns / step (log scale)", yaxis_type="log",
                    template="plotly_white")

# ---- write offline HTML (plotly.js inlined once) ----
js = plotly.offline.get_plotlyjs()
div_a = fig_a.to_html(include_plotlyjs=False, full_html=False)
div_b = fig_b.to_html(include_plotlyjs=False, full_html=False)
html = ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Logistic map precision/speed</title>" + js +
        "</head><body>" + div_a + div_b + "</body></html>")
with open("precision.html", "w") as f:
    f.write(html)
check_plotly("precision.html")
print("precision.html written")

# ---- matplotlib PNG (~600 px wide), legend outside data area ----
fig = plt.figure(figsize=(6, 7), dpi=100, constrained_layout=True)
gs = fig.add_gridspec(2, 1, height_ratios=[1.4, 1])
ax1 = fig.add_subplot(gs[0])
handles = []
for lang, bits in keys:
    steps, errs = err[(lang, bits)]
    h, = ax1.plot(steps, errs, color=col(lang), ls=styles_mpl.get(bits, "-"),
                   lw=1.8, label=f"{lang} ({bits} bits)")
    handles.append(h)
ax1.set_xlabel("step")
ax1.set_ylabel("log10 |x(n) - reference(n)|")
ax1.set_title("Logistic map error vs 2048-bit reference")
ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[1])
bars = ax2.bar(labels, vals, color=[col(l) for l, _, _ in speed])
ax2.set_yscale("log")
ax2.set_ylabel("ns / step (log scale)")
ax2.set_title(f"Speed (best of 3 runs)")
ax2.tick_params(axis="x", labelsize=8)
for b, v in zip(bars, vals):
    ax2.annotate(f"{v:.0f}", (b.get_x() + b.get_width()/2, v),
                 ha="center", va="bottom", fontsize=8)

fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False,
            fontsize=8, handlelength=2.0, columnspacing=1.0)
check_figure(fig)
fig.savefig("precision.png")
print("precision.png written")
