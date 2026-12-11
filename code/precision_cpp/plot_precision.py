"""Plot errors.csv + speed.csv -> precision.html (Plotly, offline) and
precision_static.png (matplotlib, 600 px wide).

(a) log10 |x(n) - reference(n)| vs step, one line per precision;
    hover shows bits, step, error.
(b) bar chart of ns/step per precision (log scale).
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = {53: "#d62728", 128: "#1f77b4", 256: "#2ca02c"}

def label(bits):
    return "double (53 bits)" if bits == 53 else f"{bits} bits"

# ---------- read data ----------
series = {}
with open("errors.csv", newline="") as f:
    for row in csv.DictReader(f):
        b = int(row["bits"])
        series.setdefault(b, ([], []))
        series[b][0].append(int(row["step"]))
        series[b][1].append(float(row["log10_abs_err"]))

speed = []
with open("speed.csv", newline="") as f:
    for row in csv.DictReader(f):
        speed.append((int(row["bits"]), int(row["N"]),
                      float(row["seconds"]), float(row["ns_per_step"])))

assert series and speed, "no data rows"
for b in series:
    assert len(series[b][0]) == 400, (b, len(series[b][0]))

# ---------- Plotly HTML ----------
fig = make_subplots(
    rows=2, cols=1,
    subplot_titles=("Logistic map: log10 |x(n) - reference(n)| vs step",
                    "Speed: nanoseconds per step (log scale)"),
    vertical_spacing=0.10, row_heights=[0.62, 0.38],
)
for b in sorted(series):
    steps, errs = series[b]
    lin = [10.0 ** e for e in errs]
    fig.add_trace(go.Scatter(
        x=steps, y=errs, mode="lines", name=label(b),
        customdata=[[b, v] for v in lin],
        hovertemplate=("bits: %{customdata[0]}<br>step: %{x}"
                       "<br>error: %{customdata[1]:.3e}"
                       "<br>log10|err|: %{y:.3f}<extra></extra>"),
        line=dict(color=COLORS[b], width=2),
    ), row=1, col=1)

fig.add_trace(go.Bar(
    x=[label(b) for b, _, _, _ in speed],
    y=[ns for _, _, _, ns in speed],
    marker_color=[COLORS[b] for b, _, _, _ in speed],
    customdata=[[b, n, s] for b, n, s, _ in speed],
    hovertemplate=("bits: %{customdata[0]}<br>N: %{customdata[1]}"
                   "<br>seconds: %{customdata[2]:.3f}"
                   "<br>ns/step: %{y:.2f}<extra></extra>"),
), row=2, col=1)

fig.update_xaxes(title_text="step n", row=1, col=1)
fig.update_yaxes(title_text="log10 |error|", row=1, col=1)
fig.update_yaxes(title_text="ns per step", type="log", row=2, col=1)
fig.update_layout(
    title_text="Logistic map x(n+1)=4x(1-x), x(0)=0.1 - C++/MPFR benchmark",
    height=780, width=900, hovermode="closest",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
fig.write_html("precision.html", include_plotlyjs=True)  # offline
# sanity: the bar panel really is on a log axis
layout = fig.to_dict()["layout"]
log_ok = any(ax.get("type") == "log" for k, ax in layout.items() if k.startswith("yaxis"))
print("precision.html written; log y-axis present:", log_ok)

# ---------- matplotlib PNG (600 px wide) ----------
fig2, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(6.0, 5.6), dpi=100, gridspec_kw={"height_ratios": [2.2, 1.0]})
for b in sorted(series):
    steps, errs = series[b]
    ax1.plot(steps, errs, color=COLORS[b], lw=1.8, label=label(b))
ax1.set_title("(a) error growth vs step", fontsize=10)
ax1.set_xlabel("step n", fontsize=9)
ax1.set_ylabel(r"log$_{10}$ |x(n) - reference(n)|", fontsize=9)
ax1.legend(loc="upper left", fontsize=8)          # data-free region
ax1.grid(alpha=0.3)
ax1.tick_params(labelsize=8)

bars = ax2.bar([label(b) for b, _, _, _ in speed],
               [ns for _, _, _, ns in speed],
               color=[COLORS[b] for b, _, _, _ in speed])
ax2.bar_label(bars, labels=[f"{ns:.2f}" for _, _, _, ns in speed],
              padding=2, fontsize=8)
ax2.set_yscale("log")
ax2.set_title("(b) speed: ns per step (log scale)", fontsize=10)
ax2.set_ylabel("ns per step", fontsize=9)
ax2.grid(alpha=0.3, axis="y")
ax2.tick_params(labelsize=8)
ax2.margins(x=0.2)

fig2.tight_layout()
fig2.savefig("precision_static.png", dpi=100)
w, h = fig2.get_size_inches() * fig2.dpi
print(f"precision_static.png written: {w:.0f} x {h:.0f} px")
