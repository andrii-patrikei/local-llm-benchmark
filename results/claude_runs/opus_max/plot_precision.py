"""Plots for the logistic-map precision benchmark.

Reads errors.csv, accuracy.csv and speed.csv (every language found in them,
so R and Python rows added later show up automatically) and writes
  precision.html  interactive Plotly page (offline, plotly.js embedded)
  precision.png   static matplotlib version, 600 x 760 px
Colour = precision (bits), the same in both panels.
Language = line style in (a) and hatch pattern + label in (b).
"""
import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

# Categorical slots 1-3 of the validated default palette (blue, orange, aqua),
# then the next slots in fixed order for any other precision added later.
COLORS = {53: "#257de0", 128: "#f47230", 256: "#00b894"}
SPARE_COLORS = ["#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LANG_ORDER = ["C++", "R", "Python"]
DASH_PLOTLY = {"C++": "solid", "R": "dash", "Python": "dot"}
DASH_MPL = {"C++": "-", "R": "--", "Python": ":"}
HATCH_PLOTLY = {"C++": "", "R": "/", "Python": "."}
HATCH_MPL = {"C++": "", "R": "//", "Python": ".."}
TEXT = "#191919"
TEXT2 = "#666666"


def read_rows(path, header):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        print(f"{path}: columns {reader.fieldnames}")
        if reader.fieldnames != header:
            raise SystemExit(f"{path}: expected columns {header}")
        return list(reader)


def color_for(bits):
    if bits not in COLORS:
        COLORS[bits] = SPARE_COLORS[len(COLORS) - 3]
    return COLORS[bits]


def lang_key(lang):
    return (LANG_ORDER.index(lang) if lang in LANG_ORDER else len(LANG_ORDER), lang)


def bits_label(bits):
    return "53 (double)" if bits == 53 else str(bits)


# ---- read data ---------------------------------------------------------------
err_rows = read_rows("errors.csv", ["language", "bits", "step", "log10_abs_err"])
acc_rows = read_rows("accuracy.csv", ["language", "bits", "first_bad_step"])
spd_rows = read_rows("speed.csv", ["language", "bits", "N", "seconds", "ns_per_step"])
print("plotting columns: errors.csv 'step' vs 'log10_abs_err'; speed.csv 'ns_per_step'")

runs = {}  # (language, bits) -> (steps, log10 errors)
for r in err_rows:
    runs.setdefault((r["language"], int(r["bits"])), []).append(
        (int(r["step"]), float(r["log10_abs_err"]))  # float() accepts "-Inf"
    )
for key in runs:
    arr = np.array(sorted(runs[key]), dtype=float)
    lg = arr[:, 1]
    lg[~np.isfinite(lg)] = np.nan  # an exact zero error cannot be drawn on a log axis
    runs[key] = (arr[:, 0].astype(int), lg)
    print(f"  run {key}: steps shape {runs[key][0].shape}, "
          f"steps {runs[key][0][0]}..{runs[key][0][-1]}")
run_keys = sorted(runs, key=lambda k: (lang_key(k[0]), k[1]))

first_bad = {}
for r in acc_rows:
    v = r["first_bad_step"]
    first_bad[(r["language"], int(r["bits"]))] = None if v == "NA" else int(v)

speed = {}  # (language, bits) -> dict
for r in spd_rows:
    speed[(r["language"], int(r["bits"]))] = {
        "N": int(r["N"]), "seconds": float(r["seconds"]), "ns": float(r["ns_per_step"])}
speed_langs = sorted({k[0] for k in speed}, key=lang_key)
speed_bits = sorted({k[1] for k in speed})
print(f"  speed: languages {speed_langs}, bits {speed_bits}")
for k in sorted(speed, key=lambda k: (lang_key(k[0]), k[1])):
    print(f"    {k}: {speed[k]['ns']:.3f} ns/step")


def run_name(lang, bits):
    fb = first_bad.get((lang, bits))
    prec = "double (53 bits)" if bits == 53 else f"{bits} bits"
    return f"{lang} {prec}, first bad step {fb if fb is not None else 'none'}"


def bar_text(lang, ns):
    return f"{ns:.3g} ns" if len(speed_langs) == 1 else f"{lang}: {ns:.3g} ns"


ns_all = [v["ns"] for v in speed.values()]
ylog_lo = math.floor(math.log10(min(ns_all)) - 0.3)
ylog_hi = math.log10(max(ns_all)) + 0.7  # room for the labels above the bars

# ---- interactive Plotly page -------------------------------------------------
fig = make_subplots(
    rows=1, cols=2, column_widths=[0.64, 0.36], horizontal_spacing=0.1,
    subplot_titles=("(a) log10 |x(n) - reference(n)| vs step",
                    "(b) time per step, log scale"))
for lang, bits in run_keys:
    steps, lg = runs[(lang, bits)]
    err = np.power(10.0, lg)
    custom = np.column_stack([np.full(steps.shape, bits), err])
    fig.add_trace(go.Scatter(
        x=steps, y=lg, mode="lines", name=run_name(lang, bits),
        line=dict(color=color_for(bits), width=2, dash=DASH_PLOTLY.get(lang, "dashdot")),
        customdata=custom,
        hovertemplate=(f"language: {lang}<br>bits: %{{customdata[0]:.0f}}<br>step: %{{x}}"
                       "<br>|error|: %{customdata[1]:.3e}<br>log10|error|: %{y:.2f}"
                       "<extra></extra>")), row=1, col=1)
    fb = first_bad.get((lang, bits))
    if fb is not None:
        fig.add_trace(go.Scatter(
            x=[fb], y=[lg[fb]], mode="markers+text", text=[str(fb)],
            textposition="top left", textfont=dict(color=TEXT, size=12),
            marker=dict(color=color_for(bits), size=9, line=dict(color="white", width=2)),
            showlegend=False,
            hovertemplate=(f"{lang}, {bits} bits<br>first step with |error| > 1e-6: {fb}"
                           "<extra></extra>")), row=1, col=1)
fig.add_hline(y=-6, line=dict(color=TEXT2, width=1, dash="dash"), row=1, col=1,
              annotation_text="threshold 1e-6", annotation_position="bottom right",
              annotation_font=dict(color=TEXT2, size=11))

xcats = [bits_label(b) for b in speed_bits]
for lang in speed_langs:
    bits_here = [b for b in speed_bits if (lang, b) in speed]
    vals = [speed[(lang, b)] for b in bits_here]
    fig.add_trace(go.Bar(
        x=[bits_label(b) for b in bits_here], y=[v["ns"] for v in vals], name=lang,
        showlegend=False,
        marker=dict(color=[color_for(b) for b in bits_here], line=dict(color="white", width=2),
                    pattern=dict(shape=HATCH_PLOTLY.get(lang, "x"))),
        text=[bar_text(lang, v["ns"]) for v in vals], textposition="outside",
        textfont=dict(color=TEXT, size=12), cliponaxis=False,
        customdata=[[b, v["N"], v["seconds"]] for b, v in zip(bits_here, vals)],
        hovertemplate=(f"language: {lang}<br>bits: %{{customdata[0]}}<br>"
                       "ns/step: %{y:.3f}<br>N: %{customdata[1]:,}<br>"
                       "seconds: %{customdata[2]:.3f}<extra></extra>")), row=1, col=2)

fig.update_xaxes(title_text="step n", range=[0, 400], row=1, col=1)
fig.update_yaxes(title_text="log10 |error|", row=1, col=1)
fig.update_xaxes(title_text="precision (bits)", type="category",
                 categoryorder="array", categoryarray=xcats, row=1, col=2)
fig.update_yaxes(title_text="ns per step (log scale)", type="log",
                 range=[ylog_lo, ylog_hi], row=1, col=2)
fig.update_layout(
    template="plotly_white", barmode="group", height=560, width=1200,
    title=dict(text="Logistic map x(n+1) = 4x(1-x), x(0) = 0.1: accuracy and speed",
               font=dict(color=TEXT)),
    legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0),
    margin=dict(l=70, r=30, t=80, b=130), hovermode="closest")
fig.write_html("precision.html", include_plotlyjs=True, full_html=True)
print(f"precision.html written: {len(fig.data)} traces")

# ---- static matplotlib PNG (600 x 760 px) -------------------------------------
W_IN, H_IN, DPI = 6.0, 7.6, 100
fig2, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(W_IN, H_IN), dpi=DPI, layout="constrained",
    gridspec_kw=dict(height_ratios=[1.35, 1.0]))
for lang, bits in run_keys:
    steps, lg = runs[(lang, bits)]
    ax1.plot(steps, lg, color=color_for(bits), lw=1.6, ls=DASH_MPL.get(lang, "-."),
             label=run_name(lang, bits))
    fb = first_bad.get((lang, bits))
    if fb is not None:
        ax1.plot([fb], [lg[fb]], "o", ms=7, color=color_for(bits), mec="white", mew=1.5)
        ax1.annotate(str(fb), (fb, lg[fb]), xytext=(-6, 6), textcoords="offset points",
                     ha="right", fontsize=9, color=TEXT)
ax1.axhline(-6, color=TEXT2, lw=0.9, ls="--")
ax1.text(398, -6.8, "threshold 1e-6", ha="right", va="top", fontsize=8, color=TEXT2)
ax1.set_xlim(0, 400)
ax1.set_xlabel("step n")
ax1.set_ylabel("log10 |error|")
ax1.set_title("(a) log10 |x(n) - reference(n)| vs step", fontsize=10)
ax1.grid(alpha=0.3, lw=0.6)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8, frameon=False, ncol=1)

nl = len(speed_langs)
width = 0.7 / nl
for i, lang in enumerate(speed_langs):
    for j, b in enumerate(speed_bits):
        if (lang, b) not in speed:
            continue
        ns = speed[(lang, b)]["ns"]
        x = j - 0.35 + width * (i + 0.5)
        ax2.bar(x, ns, width=width, color=color_for(b), edgecolor="white", lw=2,
                hatch=HATCH_MPL.get(lang, "xx"))
        ax2.text(x, ns * 1.15, bar_text(lang, ns), ha="center", va="bottom", fontsize=9,
                 color=TEXT)
ax2.set_yscale("log")
ax2.set_ylim(10 ** ylog_lo, 10 ** ylog_hi)
ax2.set_xticks(range(len(speed_bits)), [bits_label(b) for b in speed_bits])
ax2.set_xlabel("precision (bits)")
ax2.set_ylabel("ns per step (log scale)")
ax2.set_title("(b) time per step, log scale", fontsize=10)
ax2.grid(axis="y", which="both", alpha=0.3, lw=0.6)
ax2.set_axisbelow(True)  # grid behind the bars
fig2.savefig("precision.png", dpi=DPI)  # no bbox_inches: keeps exactly 600 x 760 px
plt.close(fig2)
img = plt.imread("precision.png")
print(f"precision.png written: shape {img.shape} (rows, cols, channels)")
