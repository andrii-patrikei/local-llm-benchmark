import csv
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure, check_plotly

err_rows = list(csv.DictReader(open("errors.csv")))
spd_rows = list(csv.DictReader(open("speed.csv")))

keys = []
data = {}
for r in err_rows:
    k = (r["language"], int(r["bits"]))
    if k not in data:
        data[k] = {"step": [], "err": []}; keys.append(k)
    data[k]["step"].append(int(r["step"]))
    data[k]["err"].append(float(r["log10_abs_err"]))
for k in data:
    data[k]["step"] = np.array(data[k]["step"]); data[k]["err"] = np.array(data[k]["err"])

colors = {"Python-float": "#1f77b4", "Python-gmpy2": "#d62728", "Python-mpmath": "#2ca02c"}
styles = {53: "solid", 128: "dash", 256: "dot"}   # plotly names
mpl_styles = {53: "-", 128: "--", 256: ":"}

# ---------- Plotly ----------
fig = make_subplots(rows=1, cols=2, subplot_titles=("log10 |error| vs step", "speed (ns/step)"),
                    horizontal_spacing=0.12)
for k in keys:
    lang, bits = k
    nm = f"{lang} {bits}b" + (" (identical to gmpy2)" if lang == "Python-mpmath" else "")
    fig.add_trace(go.Scatter(x=data[k]["step"], y=data[k]["err"], mode="lines",
                             name=nm,
                             line=dict(color=colors[lang], dash=styles[bits],
                                       width=1.5 if lang == "Python-mpmath" else 2.5),
                             customdata=np.column_stack([data[k]["step"], data[k]["err"]]),
                             hovertemplate=f"{lang}, {bits} bits<br>step %{{customdata[0]:d}}<br>log10 err %{{customdata[1]:.3f}}<extra></extra>"),
                  row=1, col=1)
for r in spd_rows:
    k = (r["language"], int(r["bits"]))
    fig.add_trace(go.Bar(x=[f"{k[0]}<br>{k[1]}b"], y=[float(r["ns_per_step"])],
                         name=f"{k[0]} {k[1]}b", marker_color=colors[k[0]],
                         showlegend=False,
                         hovertemplate=f"{k[0]}, {k[1]} bits<br>%{{y:.1f}} ns/step<extra></extra>"),
                  row=1, col=2)
fig.update_yaxes(title="log10 |error|", row=1, col=1)  # values already log10 -> linear axis
fig.update_yaxes(type="log", title="ns per step (log)", row=1, col=2)
fig.update_xaxes(title="step", row=1, col=1)
fig.update_layout(template="plotly_white", title="Logistic map x'=4x(1-x): precision vs speed",
                  width=900, height=450, legend=dict(orientation="h", y=-0.15))
fig.write_html("precision.html", include_plotlyjs=True, full_html=True)
check_plotly("precision.html")

# ---------- matplotlib PNG ----------
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 6.5), constrained_layout=True)
for k in keys:
    lang, bits = k
    nm = f"{lang} {bits}b" + (" (= gmpy2)" if lang == "Python-mpmath" else "")
    ax1.plot(data[k]["step"], data[k]["err"], color=colors[lang], ls=mpl_styles[bits],
             lw=1 if lang == "Python-mpmath" else 1.8, label=nm)
ax1.set_xlabel("step"); ax1.set_ylabel("log10 |error|")  # already log10 -> linear axis
ax1.set_title("Logistic map x'=4x(1-x), x0=0.1 (2048-bit reference)")
langs = list(dict.fromkeys(r["language"] for r in spd_rows))
xs = np.arange(len(keys)); wdt = 0.8 / len(langs)
for i, r in enumerate(spd_rows):
    pass
# group bars by bits within language
labels = [f"{r['language'].replace('Python-','')} {r['bits']}b" for r in spd_rows]
vals = [float(r["ns_per_step"]) for r in spd_rows]
ax2.bar(range(len(vals)), vals, color=[colors[r["language"]] for r in spd_rows], tick_label=labels)
ax2.set_yscale("log"); ax2.set_ylabel("ns per step (log)")
ax2.tick_params(axis="x", rotation=30, labelsize=7)
handles, labs = ax1.get_legend_handles_labels()
fig2.legend(handles, labs, loc="outside lower center", ncols=3, fontsize=7)
check_figure(fig2)
fig2.savefig("precision.png", dpi=100)
print("saved precision.html, precision.png")
