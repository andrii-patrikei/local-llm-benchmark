"""Runs plot.py and writes down what it really draws (drawn.json). Only for the test, the models never see this file.

A picture can have the right size and nice colours and still be wrong. So this reads the matplotlib figure right before it is saved: which
value lies at the numbers that stand on the axes, in which cell every flower is, and all texts.
"""
import json
import runpy

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.figure import Figure
from matplotlib.text import Text

ROWS, COLS = 8, 5
drawn = {"maps": [], "flowers": [], "texts": []}


def places(axis, n):
    """Where the numbers 0 to n - 1 stand on this axis. Some programs put the first column at 0.5."""
    at = {t.get_text().strip(): p for t, p in zip(axis.get_ticklabels(), axis.get_ticklocs())}
    return [at.get(str(i)) for i in range(n)]


def read(fig):
    fig.canvas.draw()
    drawn["texts"] = sorted({t.get_text().strip() for t in fig.findobj(Text) if t.get_text().strip()})
    drawn["maps"], drawn["flowers"] = [], []
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>":
            continue
        x, y = places(ax.xaxis, COLS), places(ax.yaxis, ROWS)
        shift = x[0] if x[0] is not None else 0
        x = [shift + i if p is None else p for i, p in enumerate(x)]             # numbers that are not written: as on the other axis
        y = [shift + i if p is None else p for i, p in enumerate(y)]
        for im in ax.images:
            A = np.ma.filled(np.ma.asarray(im.get_array(), float), np.nan)
            if A.ndim == 2 and A.size == ROWS * COLS:
                x0, x1, y0, y1 = im.get_extent()
                M = np.full((ROWS, COLS), np.nan)                                # nan: the number points to an edge or beside the picture
                for r in range(ROWS):
                    for c in range(COLS):
                        j, i = (x[c] - x0) / (x1 - x0) * A.shape[1], (y[r] - y0) / (y1 - y0) * A.shape[0]
                        i = A.shape[0] - i if im.origin == "upper" else i
                        if 0 < i < A.shape[0] and 0 < j < A.shape[1] and abs(i % 1 - 0.5) < 0.3 and abs(j % 1 - 0.5) < 0.3:
                            M[r, c] = A[int(i), int(j)]
                drawn["maps"].append(M.tolist())
        for q in ax.collections:
            if isinstance(q, QuadMesh) and np.size(q.get_array()) == ROWS * COLS:
                corner = q.get_coordinates()
                A, M = np.ma.filled(np.ma.asarray(q.get_array(), float), np.nan).reshape(corner.shape[0] - 1, corner.shape[1] - 1), np.full((ROWS, COLS), np.nan)
                for (i, j), value in np.ndenumerate(A):
                    cx, cy = corner[i:i + 2, j:j + 2].mean((0, 1))
                    c, r = int(np.argmin(np.abs(np.array(x) - cx))), int(np.argmin(np.abs(np.array(y) - cy)))
                    if abs(x[c] - cx) < 0.3 and abs(y[r] - cy) < 0.3:
                        M[r, c] = value
                drawn["maps"].append(M.tolist())
            elif isinstance(q, PathCollection):
                drawn["flowers"] += [[float(a - x[0]), float(b - y[0])] for a, b in np.ma.filled(q.get_offsets(), np.nan)]
        for line in ax.lines:
            if str(line.get_linestyle()).strip().lower() in ("", "none") and str(line.get_marker()).lower() not in ("", "none"):
                drawn["flowers"] += [[float(a - x[0]), float(b - y[0])] for a, b in zip(*(np.ravel(v) for v in line.get_data()))]
    with open("drawn.json", "w", encoding="utf-8") as f:
        json.dump(drawn, f)


original = Figure.savefig


def savefig(self, *args, **options):
    read(self)
    return original(self, *args, **options)


Figure.savefig = savefig
runpy.run_path("plot.py", run_name="__main__")
