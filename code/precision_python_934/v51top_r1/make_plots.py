import csv
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from llm_tools import check_plotly
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from llm_tools import check_figure

# ---- read ALL rows from the CSVs ----
err = {}   # (lang,bits) -> list of (step, log10err or None)
order_err = []
for r in csv.DictReader(open('errors.csv')):
    key = (r['language'], int(r['bits']))
    if key not in err:
        err[key] = []
        order_err.append(key)
    e = r['log10_abs_err']
    err[key].append((int(r['step']), None if e == '' else float(e)))

speed = []   # (lang, bits, ns_per_step)
for r in csv.DictReader(open('speed.csv')):
    speed.append((r['language'], int(r['bits']), float(r['ns_per_step'])))

# consistent colors: hue per language, lightness per bits
langs = sorted({l for l, b in err} | {l for l, b, _ in speed})
base = {'Python-float': '#d62728', 'Python-gmpy2': '#1f77b4', 'Python-mpmath': '#2ca02c'}
# fallback for any other languages present (C++, R, ...)
palette = ['#9467bd', '#ff7f0e', '#17becf', '#8c564b', '#e377c2']
for i, l in enumerate(langs):
    if l not in base:
        base[l] = palette[i % len(palette)]

def color_for(lang, bits):
    c = base[lang]
    if bits == 53:   f = 0.75
    elif bits == 128: f = 0.5
    else:            f = 0.28
    # darken toward black
    r, g, b = int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)
    return (r * (1 - f) + 0 * f, g * (1 - f), b * (1 - f))  # placeholder, use hex below

def shade(hexcol, f):
    r, g, b = int(hexcol[1:3], 16), int(hexcol[3:5], 16), int(hexcol[5:7], 16)
    return '#%02x%02x%02x' % (int(r * f), int(g * f), int(b * f))

def col(lang, bits):
    f = {53: 0.8, 128: 0.55, 256: 0.35}.get(bits, 0.5)
    return shade(base[lang], f)

def label(lang, bits):
    return f'{lang} ({bits} bits)'

# ---- Plotly: two subplots in one offline HTML ----
fig = make_subplots(rows=2, cols=1, subplot_titles=('log10 |error| vs step', 'speed: ns per step'),
                    vertical_spacing=0.10)
for key in order_err:
    lang, bits = key
    pts = [(s, e) for s, e in err[key] if e is not None]
    fig.add_trace(go.Scatter(
        x=[p[0] for p in pts], y=[p[1] for p in pts], mode='lines',
        name=label(lang, bits), line=dict(color=col(lang, bits), width=2),
        customdata=[[lang, bits, s, e] for s, e in pts],
        hovertemplate='language=%{customdata[0]}<br>bits=%{customdata[1]}<br>step=%{customdata[2]}<br>error=%{customdata[3]:.4g}<extra></extra>',
    ), row=1, col=1)
for lang, bits, ns in speed:
    fig.add_trace(go.Bar(
        x=[label(lang, bits)], y=[ns], name=label(lang, bits),
        marker_color=col(lang, bits),
        customdata=[[lang, bits, ns]],
        hovertemplate='language=%{customdata[0]}<br>bits=%{customdata[1]}<br>ns/step=%{customdata[2]:.2f}<extra></extra>',
    ), row=2, col=1)
fig.update_yaxes(title_text='log10 |x(n) - reference(n)|', row=1, col=1)
fig.update_yaxes(title_text='ns per step (log scale)', type='log', row=2, col=1)
fig.update_xaxes(title_text='step n', row=1, col=1)
fig.update_layout(title='Logistic map x(n+1)=4x(1-x): precision vs speed (Python)',
                  template='plotly_white', width=900, height=800,
                  legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0))
fig.write_html('precision.html', include_plotlyjs=True)
check_plotly('precision.html')
print('precision.html written and checked')

# ---- matplotlib PNG, <= 600 px wide, legend outside data area ----
plt.rcParams.update({'font.size': 9})
fig2 = plt.figure(figsize=(6, 6), constrained_layout=True)
ax1 = fig2.add_subplot(211)
ax2 = fig2.add_subplot(212)
for key in order_err:
    lang, bits = key
    pts = [(s, e) for s, e in err[key] if e is not None]
    # mpmath curves are identical to gmpy2 -> draw dashed on top
    dash = '--' if lang == 'Python-mpmath' else '-'
    lw = 1.2 if lang == 'Python-mpmath' else 1.5
    ax1.plot([p[0] for p in pts], [p[1] for p in pts], color=col(lang, bits),
             lw=lw, ls=dash, label=label(lang, bits))
ax1.set_xlabel('step n')
ax1.set_ylabel('log10 |error|')
ax1.set_title('log10 |error| vs step')
bars = ax2.bar([label(l, b) for l, b, _ in speed], [ns for _, _, ns in speed],
               color=[col(l, b) for l, b, _ in speed])
ax2.set_yscale('log')
ax2.set_ylabel('ns per step')
ax2.set_title('speed (log scale)')
ax2.set_xticks(range(len(speed)))
ax2.set_xticklabels([f'{l.replace("Python-", "")}\n{b}' for l, b, _ in speed])
# legend outside data area: one handle per unique label (first seen)
seen, handles, labels = set(), [], []
for key in order_err:
    lang, bits = key
    if label(lang, bits) not in seen:
        seen.add(label(lang, bits))
        handles.append(Line2D([], [], color=col(lang, bits), lw=2))
        labels.append(label(lang, bits))
for lang, bits, ns in speed:
    if label(lang, bits) not in seen:
        seen.add(label(lang, bits))
        handles.append(Patch(color=col(lang, bits)))
        labels.append(label(lang, bits))
fig2.legend(handles, labels, loc='outside lower center', ncol=1, frameon=False,
            labelspacing=0.8, prop={'size': 7})
check_figure(fig2)
fig2.savefig('precision.png', dpi=100)
print('precision.png written (600x600 px)')
