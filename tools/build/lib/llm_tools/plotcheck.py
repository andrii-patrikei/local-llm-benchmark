"""Check a matplotlib figure for the layout problems seen in the benchmark.

check_figure(fig) returns a list of problem strings (empty list = OK) and prints them.
It looks for:
  - text (titles, labels, tick labels, legend entries) cut off at the figure edge
  - text overlapping other text
  - legends overlapping any axes (the data area or a colourbar)
  - scatter points hidden under other points (neighbour search, fine for 100,000s of points)
  - lines drawn exactly on top of each other (one of them is invisible)
  - images drawn with different origins in one figure (orientation mismatch)
"""
import itertools
import numpy as np
from matplotlib.text import Text
from matplotlib.collections import PathCollection
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D


def _close_point_mask(p, t):
    """Boolean mask: True where a point has another point closer than t (pixels).

    Exact, and uses memory and time roughly proportional to len(p) instead of
    len(p)**2. Points go into square cells of side t/sqrt(2): two points in the
    same cell are always closer than t, so every point in a cell with 2+ points
    is hidden. A point alone in its cell only needs to be compared with points
    in the cells up to 2 steps away.
    """
    n = len(p)
    hidden = np.zeros(n, dtype=bool)
    if n < 2 or not t > 0:
        return hidden
    cs = t / np.sqrt(2.0)
    c = np.floor(p / cs).astype(np.int64)
    c -= c.min(axis=0) - 2
    w = int(c[:, 1].max()) + 3
    key = c[:, 0] * w + c[:, 1]
    order = np.argsort(key, kind="stable")
    uk, start, cnt = np.unique(key[order], return_index=True, return_counts=True)
    hidden[order[np.repeat(cnt >= 2, cnt)]] = True
    single = order[start[cnt == 1]]
    if single.size == 0:
        return hidden
    ks = key[single]
    t2 = t * t
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if dx == 0 and dy == 0:
                continue
            nk = ks + dx * w + dy
            j = np.searchsorted(uk, nk)
            j = np.minimum(j, len(uk) - 1)
            ok = uk[j] == nk
            if not ok.any():
                continue
            s_idx, cell = single[ok], j[ok]
            m = cnt[cell]
            a = np.repeat(s_idx, m)
            first = np.repeat(start[cell], m)
            within = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)
            b = order[first + within]
            d2 = ((p[a] - p[b]) ** 2).sum(axis=1)
            hit = d2 < t2
            hidden[a[hit]] = True
            hidden[b[hit]] = True
    return hidden


def _hidden_lines(ax, tol_px=0.5):
    """Pairs (bottom, top) of lines with the same points where the top one covers the bottom."""
    lines = [l for l in ax.get_lines() if l.get_visible() and len(l.get_xydata()) >= 2
             and not (l.get_label() or "").startswith("_child")]
    out = []
    disp = [ax.transData.transform(l.get_xydata()) for l in lines]
    for i, lo in enumerate(lines):
        for j, hi in enumerate(lines):
            if i == j or len(disp[i]) != len(disp[j]):
                continue
            # hi is drawn above lo if its zorder is higher, or equal and it comes later
            above = (hi.get_zorder(), j) > (lo.get_zorder(), i)
            if not above:
                continue
            if np.nanmax(np.abs(disp[i] - disp[j])) > tol_px:
                continue
            same_style = hi.get_linestyle() in ("-", "solid") or hi.get_linestyle() == lo.get_linestyle()
            if same_style and hi.get_linewidth() >= lo.get_linewidth() and hi.get_alpha() in (None, 1, 1.0):
                out.append((lo, hi))
                break
    return out


def _hidden_tick_labels(fig):
    """Tick labels outside the axis view limits are 'visible' but never drawn."""
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            span = (hi - lo) or 1.0
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                loc = tick.get_loc()
                if loc is None or loc < lo - 1e-9 * span or loc > hi + 1e-9 * span:
                    hidden.update({id(tick.label1), id(tick.label2)})
    return hidden


def _visible_texts(fig, renderer):
    out = []
    hidden = _hidden_tick_labels(fig)
    for t in fig.findobj(Text):
        if id(t) in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        ax = t.axes
        if ax is not None and not ax.get_visible():
            continue
        bb = t.get_window_extent(renderer)
        if bb.width > 0 and bb.height > 0:
            out.append((t, bb))
    return out


def check_figure(fig, min_point_gap=0.5, verbose=True):
    """Return a list of layout problems in `fig`. Call it right before savefig.

    min_point_gap: points whose centres are closer than this fraction of the
    marker diameter count as hidden.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    problems = []

    texts = _visible_texts(fig, r)
    for t, bb in texts:
        if bb.x0 < fb.x0 - 1 or bb.y0 < fb.y0 - 1 or bb.x1 > fb.x1 + 1 or bb.y1 > fb.y1 + 1:
            problems.append(f"text cut off at figure edge: {t.get_text()[:40]!r}")
    for (t1, b1), (t2, b2) in itertools.combinations(texts, 2):
        if b1.overlaps(b2):
            # tiny overlaps of 1 px between neighbouring tick labels are ignored
            w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if w > 1 and h > 1:
                problems.append(f"text overlap: {t1.get_text()[:25]!r} and {t2.get_text()[:25]!r}")

    legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend()]
    for leg in legends:
        lb = leg.get_window_extent(r)
        for ax in fig.axes:
            if not ax.get_visible():
                continue
            if lb.overlaps(ax.get_window_extent(r)):
                kind = "colourbar" if ax.get_label() == "<colorbar>" else "axes"
                problems.append(f"legend overlaps {kind} '{ax.get_title()[:30]}' (move it outside)")

    for ax in fig.axes:
        pts, diams = [], []
        for coll in ax.collections:
            if not isinstance(coll, PathCollection) or not coll.get_visible():
                continue
            off = coll.get_offsets()
            if len(off) == 0:
                continue
            pts.append(ax.transData.transform(off))
            sizes = coll.get_sizes()
            diams.append(np.sqrt(sizes.max() if len(sizes) else 36.0) * fig.dpi / 72.0)
        if not pts:
            continue
        p = np.vstack(pts)
        if len(p) < 2:
            continue
        d = max(diams)
        hidden = int(_close_point_mask(p, d * min_point_gap).sum())
        if hidden:
            problems.append(f"{hidden} of {len(p)} scatter points nearly on top of others in "
                            f"'{ax.get_title()[:30]}' (use jitter_in_cells or smaller markers)")

    for ax in fig.axes:
        for lo, hi in _hidden_lines(ax):
            problems.append(f"line {lo.get_label()!r} is completely hidden under {hi.get_label()!r} "
                            f"in '{ax.get_title()[:30]}' (identical data: make the top one thinner "
                            "or dashed, or say so in the legend)")

    origins = {}
    for ax in fig.axes:
        for im in ax.get_images():
            if isinstance(im, AxesImage):
                origins.setdefault(im.origin, []).append(ax.get_title()[:30] or "untitled")
    if len(origins) > 1:
        problems.append(f"images use different origins {origins}; grid orientation differs between panels")

    if verbose:
        print("check_figure:", "OK" if not problems else f"{len(problems)} problem(s)")
        for p in problems:
            print("  -", p)
    return problems


def grid_imshow(ax, values, origin="lower", **kw):
    """Draw a (rows, cols) grid so cell (r, c) is centred at x=c, y=r.

    Scatter points placed at (col, row) then line up with the cells, whatever
    the origin. origin='lower' puts row 0 at the bottom, 'upper' at the top.
    """
    values = np.asarray(values)
    rows, cols = values.shape
    if origin == "lower":
        extent = (-0.5, cols - 0.5, -0.5, rows - 0.5)
    else:
        extent = (-0.5, cols - 0.5, rows - 0.5, -0.5)
    im = ax.imshow(values, origin=origin, extent=extent, aspect="equal", **kw)
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    return im
