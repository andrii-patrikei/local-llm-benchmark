import csv
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from llm_tools import check_figure, check_plotly

# ---- read ALL rows from the CSVs ----
err = {}   # (lang, bits) -> (steps, log10errs)
with open('errors.csv') as f:
    r = csv.reader(f); next(r)
    for lang, bits, step, e in r:
        err.setdefault((lang, int(bits)), ([], []))
        err[(lang, int(bits))][0].append(int(step))
        err[(lang, int(bits))][1].append(float(e))
spd = {}   # (lang, bits) -> (N, ns_per_step); keep the largest-N row per pair
with open('speed.csv') as f:
    r = csv.reader(f); next(r)
    for lang, bits, N, s, ns in r:
        k = (lang, int(bits)); N = int(N)
        if k not in spd or N > spd[k][0]:
            spd[k] = (N, float(ns))

keys = sorted(err)
palette = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#a65628', '#f781bf', '#999999']
color = {k: palette[i % len(palette)] for i, k in enumerate(keys)}
label = {k: f"{k[0]} ({k[1]} bits)" for k in keys}
print("series:", [label[k] for k in keys])

# ---- Plotly: two panels in one offline HTML ----
fig = make_subplots(rows=2, cols=1, row_heights=[0.62, 0.38], vertical_spacing=0.10,
                    subplot_titles=("log10 |x(n) - reference(n)| vs step",
                                    "Speed: nanoseconds per step (best of 3, log scale)"))
for k in keys:
    steps, vals = err[k]
    fig.add_trace(go.Scatter(x=steps, y=vals, mode='lines', name=label[k],
                            line=dict(color=color[k], width=2),
                            customdata=[[k[0], k[1]]] * len(steps),
                            hovertemplate=("language=%{customdata[0]}<br>bits=%{customdata[1]}"
                                           "<br>step=%{x}<br>log10|err|=%{y:.3f}<extra></extra>")),
                  row=1, col=1)
bk = sorted(spd)
fig.add_trace(go.Bar(x=[label[k] for k in bk], y=[spd[k][1] for k in bk],
                     marker_color=[color[k] for k in bk], name="ns/step",
                     customdata=[[k[0], k[1], spd[k][0]] for k in bk],
                     hovertemplate=("language=%{customdata[0]}<br>bits=%{customdata[1]}"
                                    "<br>N=%{customdata[2]:,}<br>%{y:.1f} ns/step<extra></extra>")),
              row=2, col=1)
fig.update_yaxes(type="log", row=2)
fig.update_layout(template="plotly_white", height=780,
                  legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5))
fig.write_html("precision.html", include_plotlyjs=True, auto_open=False)
check_plotly("precision.html")
print("precision.html written and checked")

# ---- matplotlib PNG: same two plots, <=600 px wide, legend outside ----
plt.rcParams['figure.constrained_layout.use'] = True
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 5.6), dpi=100)
short = {k: f"{k[0].replace('Python-', '')} {k[1]}b" for k in keys}   # e.g. 'gmpy2 256b'
for k in keys:
    steps, vals = err[k]
    ax1.plot(steps, vals, color=color[k], lw=1.8, label=short[k])
ax1.set_xlabel("step n")
ax1.set_ylabel("log10 |x(n) - reference(n)|")
ax1.set_title("Logistic map: accuracy vs 2048-bit reference")
bars = ax2.bar([short[k] for k in bk], [spd[k][1] for k in bk],
               color=[color[k] for k in bk])
ax2.set_yscale("log")
ax2.set_ylabel("ns per step")
ax2.set_title("Speed: best of 3 runs (log scale)")
ax2.tick_params(axis='x', rotation=25)
for b, k in zip(bars, bk):
    ax2.annotate(f"{spd[k][1]:.0f}", (b.get_x() + b.get_width()/2, spd[k][1]),
                 ha='center', va='bottom', fontsize=8)
fig2.legend(loc="outside lower center", ncols=3, fontsize=8)
check_figure(fig2)
fig2.savefig("precision.png")
print("precision.png written")
