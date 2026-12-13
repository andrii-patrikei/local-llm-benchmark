"""Build logistic_explorer.html: bifurcation + Lyapunov + animated cobweb/time-series.

Run from the working-directory root (reads tmp/bif.npz).
"""
import os
import time

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

N_KEEP = 200
X0 = 0.2
LAM_CLIP = (-1.5, 0.8)          # display clip; hover shows the true lambda
LAM_RANGE = (-1.6, 0.9)


def cobweb_static(r, px):
    """Parabola y=r x(1-x) then the diagonal y=x, separated by None."""
    py = r * px * (1.0 - px)
    return px.tolist() + [None, 0.0, 1.0], py.tolist() + [None, 0.0, 1.0]


def cobweb_steps(r, x0=X0, n=40):
    """40 cobweb steps: vertical to the parabola, horizontal to the diagonal."""
    xs, ys, x = [x0], [0.0], x0
    for _ in range(n):
        y = r * x * (1.0 - x)
        xs.append(x); ys.append(y)    # vertical (x, 0) -> (x, y) via (x, y)
        xs.append(y); ys.append(y)    # horizontal (x, y) -> (y, y)
        x = y
    return xs, ys


def time_series(r, n=60, x0=X0):
    x, ys = x0, [x0]
    for _ in range(n):
        x = r * x * (1.0 - x)
        ys.append(x)
    return list(range(n + 1)), ys


t0 = time.time()
d = np.load("tmp/bif.npz")
r_grid, kept, lam = d["r_grid"], d["kept"], d["lam"]

# --- bifurcation scatter arrays (rounded to 4 decimals to keep the HTML small) ---
xv = np.round(kept, 4)
xr = np.round(np.repeat(r_grid, N_KEEP), 4)
rep2 = np.round(np.repeat(np.column_stack([r_grid, lam]), N_KEEP, axis=0), 3)
xs, ys, customdata = [], [], []
for i in range(r_grid.size):
    chunk = xv[i].tolist()
    xs.extend(chunk); xs.append(None)
    ys.extend(chunk); ys.append(None)
    customdata.extend(rep2[i * N_KEEP:(i + 1) * N_KEEP].tolist())
    customdata.append(None)   # customdata needs one row per array element

lam_plot = np.clip(lam, *LAM_CLIP)
r_plot = np.round(r_grid, 4)

px = np.linspace(0.0, 1.0, 101)
r_anim = np.linspace(2.8, 4.0, 80)

fig = make_subplots(
    rows=1, cols=3,
    subplot_titles=("Cobweb plot (x0=0.2, 40 steps)",
                    "Time series x(n), n = 0..60",
                    "Bifurcation diagram (r, x) and Lyapunov exponent λ(r)"),
    column_widths=[0.30, 0.26, 0.44], horizontal_spacing=0.07,
    specs=[[{}, {}, {"secondary_y": True}]])

# trace 0: bifurcation (Scattergl)
fig.add_trace(go.Scattergl(
    x=xs, y=ys, mode="markers",
    marker=dict(size=1, color="#2c7fb8", opacity=0.35),
    customdata=customdata,
    hovertemplate="r=%{customdata[0]:.3f}<br>x=%{y:.4f}<br>λ(r)=%{customdata[1]:.3f}"
                  "<extra>bifurcation</extra>",
    name="bifurcation"), row=1, col=3)

# trace 1: Lyapunov exponent on the secondary y-axis (hover shows true lambda)
fig.add_trace(go.Scatter(
    x=r_plot, y=lam_plot, mode="lines",
    line=dict(color="#d62728", width=1.5),
    customdata=np.round(lam, 3),
    hovertemplate="r=%{x:.3f}<br>λ=%{customdata:.3f}<extra>Lyapunov</extra>",
    name="λ(r)"), row=1, col=3, secondary_y=True)

# trace 2: dashed lambda = 0 line on the secondary axis
fig.add_trace(go.Scatter(
    x=[2.5, 4.0], y=[0.0, 0.0], mode="lines",
    line=dict(color="gray", dash="dash", width=1),
    hoverinfo="skip", name="λ=0"), row=1, col=3, secondary_y=True)

# traces 3-6: animated per frame (cobweb parts, cobweb steps, time series, v-line)
r0 = r_anim[0]
sx, sy = cobweb_static(r0, px)
cx, cy = cobweb_steps(r0)
tx, ty = time_series(r0)
fig.add_trace(go.Scatter(x=sx, y=sy, mode="lines",
                         line=dict(color="#999999", width=1), hoverinfo="skip",
                         name="parabola + y=x"), row=1, col=1)
fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines",
                         line=dict(color="#1f77b4", width=1.2), hoverinfo="skip",
                         name="cobweb"), row=1, col=1)
fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines+markers",
                         marker=dict(size=3, color="#2ca02c"),
                         line=dict(color="#2ca02c", width=1.5),
                         hovertemplate="n=%{x}<br>x=%{y:.4f}<extra></extra>",
                         name="x(n)"), row=1, col=2)
fig.add_trace(go.Scatter(x=[r0, r0], y=[0.0, 1.0], mode="lines",
                         line=dict(color="red", width=2),
                         hovertemplate="r=%{x:.3f}<extra></extra>",
                         name="current r"), row=1, col=3)

# --- frames ---
frames = []
for i, r in enumerate(r_anim):
    sx, sy = cobweb_static(r, px)
    cx, cy = cobweb_steps(r)
    tx, ty = time_series(r)
    frames.append(go.Frame(
        name=f"r{i}", traces=[3, 4, 5, 6],
        data=[go.Scatter(x=sx, y=sy),
              go.Scatter(x=cx, y=cy),
              go.Scatter(x=tx, y=ty),
              go.Scatter(x=[r, r], y=[0.0, 1.0])]))
fig.frames = frames

# --- slider (one step per frame) ---
opts = dict(mode="immediate", frame=dict(duration=0, redraw=True),
            transition=dict(duration=0))
steps = [dict(method="animate", label=f"{r:.3f}", args=[[f"r{i}"], opts])
         for i, r in enumerate(r_anim)]
fig.update_layout(sliders=[dict(
    active=0, len=0.85, x=0.12,
    currentvalue=dict(prefix="r = ", font=dict(size=13), xanchor="left"),
    pad=dict(b=10, t=0), transition=dict(duration=0), steps=steps)])

# --- Play / Pause buttons (official plotly docs pattern: Play args=[None, opts],
#     Pause args=[[None], opts]) ---
fig.update_layout(updatemenus=[dict(
    type="buttons", showactive=False, x=0.015, xanchor="left", y=1.13, yanchor="top",
    buttons=[
        dict(label="Play", method="animate",
             args=[None, dict(mode="immediate", fromcurrent=True,
                              frame=dict(duration=60, redraw=True),
                              transition=dict(duration=0))]),
        dict(label="Pause", method="animate",
             args=[[None], dict(mode="immediate", frame=dict(duration=0,
                                                              redraw=True),
                                transition=dict(duration=0))]),
    ])])

# --- fixed axis ranges across all frames ---
fig.update_xaxes(range=[-0.02, 1.02], row=1, col=1, title_text="x")
fig.update_yaxes(range=[-0.02, 1.02], row=1, col=1, title_text="f(x)")
fig.update_xaxes(range=[-1, 61], row=1, col=2, title_text="n")
fig.update_yaxes(range=[-0.02, 1.02], row=1, col=2, title_text="x")
fig.update_xaxes(range=[2.5, 4.0], row=1, col=3, title_text="r")
fig.update_yaxes(range=[0, 1], row=1, col=3, title_text="x")

# secondary lambda axis: find its name from the lyapunov trace
yname = fig.data[1].yaxis
print(f"secondary y-axis name for lambda: {yname}")
fig.update_yaxes(title_text="λ", range=list(LAM_RANGE), color="#d62728",
                 row=1, col=3, secondary_y=True)
fig.update_layout(
    title="Logistic map explorer — x(n+1) = r·x(n)·(1−x(n)), x0 = 0.2",
    width=1300, height=600,
    margin=dict(t=100, b=130, l=60, r=60))

out = "logistic_explorer.html"
fig.write_html(out, include_plotlyjs=True, config={"responsive": True})
size = os.path.getsize(out)
print(f"wrote {out}: {size/1e6:.2f} MB ({size/1024/1024:.2f} MiB), "
      f"under 15 MB: {size < 15e6}, build time {time.time()-t0:.1f} s")

# --- trust stats ---
n_bif = sum(1 for v in xs if v is not None)
print(f"frames: {len(fig.frames)}")
print(f"slider steps: {len(fig.layout.sliders[0].steps)}")
print(f"points per trace: bifurcation={n_bif} (array length {len(xs)} incl. "
      f"{len(xs)-n_bif} None separators), customdata rows={len(customdata)}, "
      f"lambda={len(r_plot)}, zero-line=2")
per_frame = [len(fig.frames[0].data[k].x) for k in range(4)]
print(f"per frame (cobweb parts, cobweb steps, time series, v-line): {per_frame}")
print(f"frame r range: {r_anim[0]:.3f} .. {r_anim[-1]:.3f}, step {r_anim[1]-r_anim[0]:.5f}")
print(f"slider step[0].args[0] = {fig.layout.sliders[0].steps[0].args[0]}")
print(f"play button args[0] = {fig.layout.updatemenus[0].buttons[0].args[0]}, "
      f"pause button args[0] = {fig.layout.updatemenus[0].buttons[1].args[0]}")
print(f"lambda display clip {LAM_CLIP}, axis range {LAM_RANGE}; "
      f"true lam range [{lam.min():.3f}, {lam.max():.3f}]")

from llm_tools import check_plotly
problems = check_plotly(out)
print("check_plotly problems:", problems if problems else "none")
