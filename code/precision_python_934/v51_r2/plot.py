
import csv
from collections import OrderedDict
import plotly.graph_objects as go
from llm_tools import check_plotly, check_figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- load data ----------
err = OrderedDict()   # (lang,bits) -> (steps, log10errs)
with open("errors.csv") as f:
    for row in csv.DictReader(f):
        key = (row["language"], int(row["bits"]))
        err.setdefault(key, ([], []))
        err[key][0].append(int(row["step"]))
        err[key][1].append(float(row["log10_abs_err"]))

speed = []
with open("speed.csv") as f:
    for row in csv.DictReader(f):
        speed.append((row["language"], int(row["bits"]), float(row["ns_per_step"]), int(row["N"])))

order = list(err.keys())  # insertion order from accuracy run
colors = {"Python-float": "#7f7f7f", "Python-gmpy2": "#1f77b4", "Python-mpmath": "#2ca02c"}
def style(lang, bits):
    ls = "-" if bits in (53, 128) else "--"
    return colors[lang], ls

# ---------- Plotly ----------
fig = go.Figure()
# panel (a): error lines
for lang, bits in order:
    steps, errs = err[(lang, bits)]
    c, ls = style(lang, bits)
    fig.add_trace(go.Scatter(
        x=steps, y=errs, mode="lines",
        line=dict(color=c, dash={"-": "solid", "--": "dash"}[ls]),
        name=f"{lang} {bits} bits",
        customdata=[[lang, bits, s, e] for s, e in zip(steps, errs)],
        hovertemplate=("language: %{customdata[0]}<br>bits: %{customdata[1]}"
                       "<br>step: %{customdata[2]}<br>log10|error|: %{customdata[3]:.3f}"
                       "<extra></extra>"),
    ))
# panel (b): ns/step bars
labels = [f"{lang}<br>{bits} bits" for lang, bits, ns, N in speed]
vals = [ns for lang, bits, ns, N in speed]
fig.add_trace(go.Bar(
    x=labels, y=vals, name="ns/step",
    marker_color=[colors[lang] for lang, bits, ns, N in speed],
    customdata=[[N] for lang, bits, ns, N in speed],
    hovertemplate=("language: %{x}<br>ns/step: %{y:.1f}<br>N steps: %{customdata[0]}"
                   "<extra></extra>"),
))
# layout: (a) on top, (b) below
fig.layout.update(
    title="Logistic map x(n+1)=4x(1-x), x(0)=0.1: precision & speed (Python)",
    xaxis=dict(anchor="x", domain=[0, 1], title="step n", matches=None),
    yaxis=dict(anchor="y", domain=[0.55, 1.0], title="log10 |x(n) - reference(n)|"),
    xaxis2=dict(anchor="x2", domain=[0, 1], title="language / precision"),
    yaxis2=dict(anchor="y2", domain=[0.0, 0.40], title="ns per step (log scale)", type="log"),
    height=750, width=900,
    hovermode="closest",
    legend=dict(title=""),
)
fig.data[5].xaxis = "x2"
fig.data[5].yaxis = "y2"
fig.write_html("precision.html", include_plotlyjs=True)
check_plotly("precision.html")
print("wrote precision.html")

# ---------- matplotlib ----------
plt.rcParams.update({"font.size": 9})
fig2 = plt.figure(figsize=(6.0, 6.6), dpi=100, constrained_layout=True)
ax1 = fig2.add_subplot(2, 1, 1)
ax2 = fig2.add_subplot(2, 1, 2)

for lang, bits in order:
    steps, errs = err[(lang, bits)]
    c, ls = style(lang, bits)
    ax1.plot(steps, errs, color=c, linestyle=ls, linewidth=1.4,
             label=f"{lang}, {bits} bits")
ax1.set_xlabel("step n")
ax1.set_ylabel(r"log$_{10}$ |x(n) - reference(n)|")
ax1.set_title("(a) Accuracy vs reference (gmpy2, 2048 bits)")
ax1.grid(True, alpha=0.3)

bars = ax2.bar(range(len(speed)), vals,
               color=[colors[lang] for lang, bits, ns, N in speed])
ax2.set_xticks(range(len(speed)))
ax2.set_xticklabels([f"{lang.split('-')[1]}\n{bits} bits" for lang, bits, ns, N in speed])
ax2.set_yscale("log")
ax2.set_ylabel("ns per step (log scale)")
ax2.set_title("(b) Speed: N steps of the map (best of 3)")
for i, (lang, bits, ns, N) in enumerate(speed):
    ax2.text(i, ns * 1.15, f"{ns:.0f}", ha="center", va="bottom", fontsize=8)
ax2.grid(True, axis="y", alpha=0.3, which="both")

fig2.legend(loc="outside lower center", frameon=False)
check_figure(fig2)
fig2.savefig("precision.png")
print("wrote precision.png")
