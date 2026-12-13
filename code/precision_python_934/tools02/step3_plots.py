
"""Step 3: plots from ALL rows of errors.csv and speed.csv.
Layout: errors.csv row-major (language,bits,step,log10_abs_err); speed.csv (language,bits,N,seconds,ns_per_step)."""
import csv
from collections import defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure, check_plotly

# ---------- read all CSV rows ----------
err = defaultdict(list)   # (lang,bits) -> [(step, log10err)]
with open("errors.csv") as f:
    for r in csv.DictReader(f):
        err[(r["language"], int(r["bits"]))].append((int(r["step"]), float(r["log10_abs_err"])))
for k in err:
    err[k].sort()
speed = []
with open("speed.csv") as f:
    for r in csv.DictReader(f):
        speed.append((r["language"], int(r["bits"]), float(r["ns_per_step"])))

order = [("Python-float", 53), ("Python-gmpy2", 128), ("Python-gmpy2", 256),
         ("Python-mpmath", 128), ("Python-mpmath", 256)]
color = {"Python-float": "#7f7f7f", "Python-gmpy2": "#1f77b4", "Python-mpmath": "#d62728"}
# mpmath trajectories are bit-identical to gmpy2 (verified in step 1), so the curves
# overlap exactly -> give mpmath distinct line styles and say so in the legend.
DASH = {"solid": ("-", "solid"), "dash": ("--", "dash"), "dot": (":", "dot"), "dashdot": ("-.", "dashdot")}
def style(lang, bits):
    if lang == "Python-float":
        return color[lang], "solid"
    if lang == "Python-gmpy2":
        return color[lang], "dash" if bits == 128 else "solid"
    return color[lang], "dot" if bits == 128 else "dashdot"
def label(lang, bits):
    s = f"{lang} / {bits} bits"
    return s + " (= gmpy2)" if lang == "Python-mpmath" else s

# ---------- (a) Plotly HTML ----------
fig = make_subplots(rows=2, cols=1,
                    subplot_titles=("(a) log10 |error| vs step  (threshold 1e-6)",
                                    "(b) speed: ns per step (log scale)"),
                    vertical_spacing=0.14, row_heights=[0.58, 0.42])
for lang, bits in order:
    steps, logs = zip(*err[(lang, bits)])
    c, ls = style(lang, bits)
    fig.add_trace(go.Scatter(x=list(steps), y=list(logs), mode="lines",
                            name=label(lang, bits),
                            line=dict(color=c, dash=ls, width=2),
                            customdata=[[lang, bits]] * len(steps),
                            hovertemplate="language: %{customdata[0]}<br>bits: %{customdata[1]}"
                                          "<br>step: %{x}<br>error: %{y:.4g}<extra></extra>"),
                  row=1, col=1)
labels = [f"{lang.replace('Python-', '')}\n{bits} bits" for lang, bits, _ in speed]
vals = [v for _, _, v in speed]
bcolors = [color[lang] for lang, _, _ in speed]
fig.add_trace(go.Bar(x=labels, y=vals, marker_color=bcolors,
                     text=[f"{v:.1f}" for v in vals], textposition="outside",
                     customdata=[[lang, bits] for lang, bits, _ in speed],
                     hovertemplate="language: %{customdata[0]}<br>bits: %{customdata[1]}"
                                   "<br>ns/step: %{y:.2f}<extra></extra>"),
              row=2, col=1)
fig.add_hline(y=-6, row=1, col=1, line=dict(color="black", width=1, dash="dot"))
fig.update_annotations(font_size=13)
fig.update_yaxes(range=[-85, 1], title_text="log10 |x - reference|", row=1, col=1)
fig.update_yaxes(type="log", title_text="ns per step", row=2, col=1)
fig.update_xaxes(title_text="step n", row=1, col=1)
fig.update_layout(title="Logistic map x(n+1)=4x(1-x), x0=0.1 — Python accuracy & speed",
                  height=750, width=700, boxmode="overlay")
fig.write_html("precision.html", include_plotlyjs=True)
issues = check_plotly("precision.html")
print("check_plotly:", issues if issues else "OK")

# ---------- (b) matplotlib PNG (<= 600 px wide) ----------
plt.rcParams.update({"font.size": 9})
fig2, (ax0, ax1) = plt.subplots(2, 1, figsize=(5.85, 6.3), dpi=100,
                                constrained_layout=True,
                                gridspec_kw={"height_ratios": [1.4, 1]})
handles = []
for lang, bits in order:
    steps, logs = zip(*err[(lang, bits)])
    c, ls = style(lang, bits)
    ax0.plot(steps, logs, color=c, ls=DASH[ls][0], lw=1.8, label=label(lang, bits))
    handles.append(matplotlib.lines.Line2D([], [], color=c, ls=DASH[ls][0], lw=2,
                                           label=label(lang, bits)))
ax0.axhline(-6, color="black", lw=1, ls=":", label="threshold 1e-6")
handles.append(matplotlib.lines.Line2D([], [], color="black", lw=1, ls=":", label="threshold 1e-6"))
ax0.set_xlabel("step n"); ax0.set_ylabel("log10 |x - reference|")
ax0.set_title("(a) accuracy vs 2048-bit reference"); ax0.set_ylim(-85, 1)
ax1.bar(range(len(speed)), vals, color=bcolors)
ax1.set_yscale("log")
ax1.set_xticks(range(len(speed)))
ax1.set_xticklabels([f"{lang.replace('Python-', '')}\n{bits}" for lang, bits, _ in speed])
ax1.set_ylabel("ns per step"); ax1.set_title("(b) speed (best of 3)")
for i, v in enumerate(vals):
    ax1.text(i, v * 1.15, f"{v:.1f}", ha="center", fontsize=8)
fig2.legend(handles, [h.get_label() for h in handles], loc="outside lower center", ncols=2)
issues = check_figure(fig2)
print("check_figure:", issues if issues else "OK")
fig2.savefig("precision.png", bbox_inches="tight")
print("precision.png saved")
