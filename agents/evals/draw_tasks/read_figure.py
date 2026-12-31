"""Runs plot.py and writes down what the figure really holds, right before it is saved (drawn.npz). Only for the test, the models never see it."""
import json
import runpy

import matplotlib

matplotlib.use("Agg")
import numpy as np
from llm_tools import check_figure
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.colors import to_rgba_array
from matplotlib.figure import Figure

save, seen = Figure.savefig, {}


def points(ax):
    """Everything drawn as single points: places and colours"""
    P, C = [], []
    for c in ax.collections:
        if isinstance(c, PathCollection) and c.get_visible() and len(c.get_offsets()):
            xy = np.ma.filled(np.ma.asarray(c.get_offsets(), float), np.nan)
            c.update_scalarmappable()
            col = c.get_facecolor() if len(c.get_facecolor()) else c.get_edgecolor()
            P.append(xy)
            C.append(np.resize(col, (len(xy), 4)) if len(col) else np.zeros((len(xy), 4)))
    for line in ax.lines:
        if line.get_visible() and line.get_marker() not in ("None", None, "", " ") and len(line.get_xdata()):
            xy = np.column_stack([np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)])
            P.append(xy)
            C.append(np.resize(to_rgba_array(line.get_markerfacecolor()), (len(xy), 4)))
    return (np.vstack(P), np.vstack(C)) if P else (np.zeros((0, 2)), np.zeros((0, 4)))


def grids(ax):
    """Every grid of numbers: (values, x of the columns, y of the rows, colours)"""
    out = []
    for im in ax.images:
        A = im.get_array()
        if not im.get_visible() or A is None or np.ndim(A) != 2:
            continue
        l, r, b, t = im.get_extent()
        m, n = A.shape
        x, y = l + (np.arange(n) + .5) * (r - l) / n, b + (np.arange(m) + .5) * (t - b) / m
        out.append((A, x, y if im.origin == "lower" else y[::-1], im.to_rgba(A, bytes=True)))
    for q in ax.collections:
        if isinstance(q, QuadMesh) and q.get_visible() and q.get_array() is not None:
            K = q.get_coordinates()
            A = np.ma.asarray(q.get_array())
            m, n = K.shape[0] - 1, K.shape[1] - 1
            if A.size == m * n:
                A = A.reshape(m, n)
                x, y = (K[0, :-1, 0] + K[0, 1:, 0]) / 2, (K[:-1, 0, 1] + K[1:, 0, 1]) / 2
            elif A.size == (m + 1) * (n + 1):                         # gouraud: the values lie on the corners
                A = A.reshape(m + 1, n + 1)
                x, y = K[0, :, 0], K[:, 0, 1]
            else:
                continue
            out.append((A, x, y, q.to_rgba(A, bytes=True)))
    return out


def read(fig):
    fig.canvas.draw()
    out, about = {}, []
    everywhere = [t.get_text() for t in fig.texts]
    for name in ("_suptitle", "_supxlabel", "_supylabel"):
        t = getattr(fig, name, None)
        everywhere.append(t.get_text() if t is not None else "")
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        bar = ax.get_label() == "<colorbar>" or hasattr(ax, "_colorbar")          # a bar in its own place has no label
        k = len(about)
        G = [] if bar else grids(ax)
        P, C = (np.zeros((0, 2)), np.zeros((0, 4))) if bar else points(ax)
        t = ax.transData.transform([(0, 0), (1, 0), (0, 1)])
        about.append({"bar": bar, "title": " ".join(ax.get_title(loc=s) for s in ("left", "center", "right")).strip(), "x": ax.get_xlabel(), "y": ax.get_ylabel(),
                      "xlim": list(map(float, ax.get_xlim())), "ylim": list(map(float, ax.get_ylim())), "legend": ax.get_legend() is not None, "grids": len(G),
                      "unit": [float(np.hypot(*(t[1] - t[0]))), float(np.hypot(*(t[2] - t[0])))], "texts": [s.get_text() for s in ax.texts]})
        out[f"p{k}"], out[f"c{k}"] = P, C
        for g, (A, x, y, rgb) in enumerate(G):
            out[f"g{k}_{g}"], out[f"x{k}_{g}"], out[f"y{k}_{g}"], out[f"r{k}_{g}"] = np.ma.filled(np.ma.asarray(A, float), np.nan), np.asarray(x, float), np.asarray(y, float), rgb
    layout = [p for p in check_figure(fig, verbose=False) if "scatter points" not in p and "legend overlaps axes" not in p]
    out["about"] = np.array(json.dumps({"axes": about, "legend": bool(fig.legends), "everywhere": everywhere, "layout": layout}))
    return out


def savefig(self, *a, **k):
    save(self, *a, **k)
    if not seen:                                                     # only the first picture counts
        seen.update(read(self))
        np.savez("drawn.npz", **seen)


Figure.savefig = savefig
runpy.run_path("plot.py", run_name="__main__")
