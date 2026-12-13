
import csv
from llm_tools import check_figure, check_plotly
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- load data ----------
with open("errors.csv", newline="") as f:
    r = csv.reader(f); err_header = next(r); err_rows = list(r)
with open("speed.csv", newline="") as f:
    r = csv.reader(f); spd_header = next(r); spd_rows = list(r)
print("errors.csv header:", err_header)
print("speed.csv  header:", spd_header)

order = [("Python-float", "53"), ("Python-gmpy2", "128"), ("Python-gmpy2", "256"),
         ("Python-mpmath", "128"), ("Python-mpmath", "256")]
colors = {"Python-float": "#7f7f7f", "Python-gmpy2": "#1f77b4",
          "Python-gmpy2-256": "#9467bd", "Python-mpmath": "#ff7f0e", "Python-mpmath-256": "#d62728"}
def col(lang, bits):
    key = f"{lang}-{bits}" if lang != "Python-float" else lang
    return colors.get(key, colors.get(lang, "#000000"))
def label(lang, bits, short=False):
    s = lang.replace("Python-", "")
    return f"{s} {bits}" if short else f"{s} ({bits} bits)"

# group error rows per config: (lang,bits) -> (steps, log10errs)
series = {}
for row in err_rows:
    lang, bits, step, e = row[0], row[1], int(row[2]), float(row[3])
    series.setdefault((lang, bits), ([], []))[0].append(step)
    series.setdefault((lang, bits), ([], []))[1].append(e)
for k in series:
    s = sorted(range(len(series[k][0])), key=lambda i: series[k][0][i])
    series[k] = ([series[k][0][i] for i in s], [series[k][1][i] for i in s])

# gmpy2 and mpmath agree bit-for-bit; draw gmpy2 (dashed) ON TOP of mpmath (solid)
draw_order = [("Python-float", "53"), ("Python-mpmath", "128"), ("Python-mpmath", "256"),
              ("Python-gmpy2", "128"), ("Python-gmpy2", "256")]

# ---------- Plotly figure (a): log10|error| vs step ----------
fig_a = go.Figure()
for lang, bits in draw_order:
    steps, errs = series[(lang, bits)]
    custom = [[lang, bits, f"{10**e:.3e}"] for e in errs]
    fig_a.add_trace(go.Scatter(
        x=steps, y=errs, mode="lines", name=label(lang, bits),
        line=dict(color=col(lang, bits), width=2,
                  dash="dash" if lang == "Python-gmpy2" else "solid"),
        customdata=custom,
        hovertemplate=("language: %{customdata[0]}<br>bits: %{customdata[1]}"
                       "<br>step: %{x}<br>error: %{customdata[2]}"
                       "<br>log10|err|: %{y:.3f}<extra></extra>")))
fig_a.add_hline(y=-6, line=dict(color="black", dash="dash", width=1),
                annotation_text="1e-6 threshold", annotation_position="bottom right")
fig_a.update_layout(title="Logistic map x(n+1)=4x(1-x): |error| vs 2048-bit reference",
                    xaxis_title="step n", yaxis_title="log10 |x(n) - reference(n)|",
                    template="plotly_white", legend_title="language / precision")

# ---------- Plotly figure (b): ns/step bar chart ----------
spd = {(row[0], row[1]): float(row[4]) for row in spd_rows}
blangs, bvals, bcolors, btxt = [], [], [], []
for lang, bits in order:
    blangs.append(label(lang, bits, short=True)); bvals.append(spd[(lang, bits)])
    bcolors.append(col(lang, bits)); btxt.append(f"{spd[(lang, bits)]:.1f}")
fig_b = go.Figure(go.Bar(x=blangs, y=bvals, marker_color=bcolors, text=btxt,
                         textposition="outside",
                         hovertemplate="language+bits: %{x}<br>ns/step: %{y:.1f}<extra></extra>"))
fig_b.update_layout(title="Speed: nanoseconds per map step (best of 3 runs)",
                    yaxis_title="ns per step (log scale)", xaxis_title="language / precision",
                    yaxis_type="log", template="plotly_white")

# ---------- write one offline HTML with both figures ----------
div_a = fig_a.to_html(include_plotlyjs=True, full_html=False, div_id="figA")
div_b = fig_b.to_html(include_plotlyjs=False, full_html=False, div_id="figB")
html = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>precision.html</title></head>"
        "<body style='font-family:sans-serif;margin:16px'>"
        "<h1>High-precision logistic map: accuracy and speed (Python)</h1>"
        + div_a + div_b + "</body></html>")
with open("precision.html", "w") as f:
    f.write(html)
print("wrote precision.html")
probs = check_plotly("precision.html")
print("check_plotly problems:", probs if probs else "none")

# ---------- matplotlib PNG (<=600 px wide), legend outside data area ----------
fig = plt.figure(constrained_layout=True, figsize=(6.0, 6.2), dpi=100)
gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1.0])
ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])

handles, labels = [], []
for lang, bits in draw_order:
    steps, errs = series[(lang, bits)]
    h, = ax1.plot(steps, errs, color=col(lang, bits), lw=1.8,
                  ls="--" if lang == "Python-gmpy2" else "-",
                  label=label(lang, bits, short=True))
    handles.append(h); labels.append(label(lang, bits, short=True))
ax1.axhline(-6, color="black", ls="--", lw=1)
handles.append(plt.Line2D([], [], color="black", ls="--", lw=1)); labels.append("1e-6 thr")
ax1.set_xlabel("step n"); ax1.set_ylabel(r"log$_{10}$ |x(n) $-$ reference(n)|")
ax1.set_title("Accuracy vs 2048-bit reference")

bars = ax2.bar(range(len(bvals)), bvals, color=bcolors)
ax2.set_yscale("log")
ax2.set_xticks(range(len(blangs)), blangs, rotation=20, ha="right", fontsize=8)
ax2.set_ylabel("ns per step"); ax2.set_title("Speed (best of 3 runs)")
for i, v in enumerate(bvals):
    ax2.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 3),
                 ha="center", fontsize=8)
fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=8)
problems = check_figure(fig)
print("check_figure problems:", problems if problems else "none")
fig.savefig("precision.png", dpi=100)
print("wrote precision.png")
