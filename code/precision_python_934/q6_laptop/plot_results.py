import csv, math
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure, check_plotly

# ---- load ALL rows from the CSVs ----
err = {}   # (lang,bits) -> (steps, log10errs, errstr)
with open("errors.csv") as f:
    for r in csv.DictReader(f):
        err.setdefault((r["language"], int(r["bits"])), ([], [], []))
        err[(r["language"], int(r["bits"]))][0].append(int(r["step"]))
        l10 = float(r["log10_abs_err"])
        err[(r["language"], int(r["bits"]))][1].append(l10)
        err[(r["language"], int(r["bits"]))][2].append(f"{10**l10:.3e}")
speed = []
with open("speed.csv") as f:
    for r in csv.DictReader(f):
        speed.append((r["language"], int(r["bits"]), int(r["N"]), float(r["seconds"]), float(r["ns_per_step"])))

keys = sorted(err.keys(), key=lambda k: (k[0], k[1]))
colors = {"Python-float": "#1f77b4", "Python-gmpy2": "#d62728", "Python-mpmath": "#2ca02c"}
def col(lang, bits):
    base = matplotlib.colors.to_rgb(colors[lang])
    if bits == 128:
        return matplotlib.colors.to_hex(base)
    lighter = tuple(0.45 + 0.55*c for c in base)   # lighter shade for 256
    return matplotlib.colors.to_hex(lighter)

# ================= Plotly HTML =================
fig = make_subplots(rows=2, cols=1, subplot_titles=("(a) logistic map: log10 |error| vs step",
                                                    "(b) speed: ns per step (log scale)"),
                    vertical_spacing=0.12, row_heights=[0.6, 0.4])
for lang, bits in keys:
    steps, l10, estr = err[(lang, bits)]
    fig.add_scatter(x=steps, y=l10, mode="lines", name=f"{lang} ({bits} bits)",
                    customdata=estr,
                    hovertemplate=("language: " + lang + "<br>bits: " + str(bits) +
                                   "<br>step: %{x}<br>log10|err|: %{y:.3f}<br>|err|: %{customdata}" +
                                   "<extra></extra>"),
                    line=dict(color=col(lang, bits), width=2), row=1, col=1)
labels = [f"{l}\n{b}b" for l, b, *_ in speed]
vals = [s[4] for s in speed]
fig.add_bar(x=labels, y=vals, name="ns/step",
            hovertemplate="%{x}<br>%{y:.1f} ns/step<extra></extra>",
            marker_color=[col(l, b) for l, b, *_ in speed], row=2, col=1)
for i, v in enumerate(vals):
    fig.add_annotation(x=i, y=v, text=f"{v:.0f}", showarrow=False,
                       textangle=0, font_size=10, row=2, col=1)
fig.update_yaxes(type="log", title_text="ns per step", row=2, col=1)
fig.update_xaxes(title_text="step n", row=1, col=1)
fig.update_yaxes(title_text="log10 |x(n) - reference(n)|", row=1, col=1)
fig.update_layout(template="plotly_white", height=750, width=900,
                  title="Logistic map x(n+1)=4x(n)(1-x(n)): accuracy and speed in Python")
fig.write_html("precision.html", include_plotlyjs=True, full_html=True)
check_plotly("precision.html")
print("wrote precision.html")

# ================= matplotlib PNG =================
plt.rcParams.update({"font.size": 9})
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 7.2), constrained_layout=True)
for lang, bits in keys:
    steps, l10, _ = err[(lang, bits)]
    ax1.plot(steps, l10, lw=1.6, color=col(lang, bits), label=f"{lang} ({bits}b)")
ax1.set_xlabel("step n"); ax1.set_ylabel(r"log$_{10}$ |x(n) $-$ reference(n)|")
ax1.set_title("(a) error growth vs 2048-bit reference", fontsize=10)
ax1.grid(alpha=0.3)
bars = ax2.bar(range(len(speed)), vals, color=[col(l, b) for l, b, *_ in speed])
ax2.set_yscale("log")
ax2.set_ylim(top=max(vals) * 60)   # headroom so value labels are not clipped
ax2.set_xticks(range(len(speed)), labels, fontsize=8)
ax2.set_ylabel("ns per step")
ax2.set_title("(b) speed (best of 3 runs)", fontsize=10)
for rect, v in zip(bars, vals):
    ax2.text(rect.get_x() + rect.get_width()/2, v*1.15, f"{v:.0f}",
             ha="center", va="bottom", fontsize=8)
ax2.grid(axis="y", alpha=0.3)
fig2.legend(loc="outside lower center", ncols=3, frameon=False)
check_figure(fig2)
fig2.savefig("precision.png", dpi=100)
print("wrote precision.png")
