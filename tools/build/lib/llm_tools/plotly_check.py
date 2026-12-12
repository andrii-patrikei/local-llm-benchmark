"""Check a Plotly figure (or a saved HTML file) for the hover and axis bugs seen in the benchmark.

check_plotly(fig_or_html_path) returns a list of problem strings and prints them:
  - customdata that is not one row per point (hover shows data for the first point only)
  - hovertemplate asking for customdata[k] when rows have fewer than k+1 values
  - a title that says "log" while the axis is linear (or the reverse)
"""
import base64
import json
import re

import numpy as np

_SIZES = {"i1": 1, "u1": 1, "i2": 2, "u2": 2, "i4": 4, "u4": 4, "f4": 4, "f8": 8}


def _decode(v):
    """Return a list/array for plain lists and Plotly's typed arrays ({'dtype','bdata','shape'})."""
    if isinstance(v, dict) and "bdata" in v:
        arr = np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"]))
        if "shape" in v:
            shape = v["shape"]
            shape = [int(s) for s in (shape.split(",") if isinstance(shape, str) else shape)]
            arr = arr.reshape(shape)
        return arr
    return v


def _figures_from_html(path):
    """Parse every Plotly.newPlot("id", data, layout, ...) call with a real JSON decoder."""
    s = open(path, encoding="utf-8").read()
    dec = json.JSONDecoder()
    figs = []
    for m in re.finditer(r"Plotly\.newPlot\(", s):
        i = m.end()
        try:
            parts = []
            for _ in range(3):                      # id, data, layout
                while s[i] in " \n\r\t,":
                    i += 1
                obj, i = dec.raw_decode(s, i)
                parts.append(obj)
        except (json.JSONDecodeError, IndexError):
            continue
        if isinstance(parts[1], list) and isinstance(parts[2], dict):
            figs.append({"data": parts[1], "layout": parts[2]})
    return figs


def _title_text(t):
    if isinstance(t, dict):
        return t.get("text") or ""
    return t or ""


def check_plotly(fig_or_path, verbose=True):
    if isinstance(fig_or_path, str):
        figs = _figures_from_html(fig_or_path)
        if not figs:
            problems = ["could not find a Plotly figure in the HTML"]
            if verbose:
                print("check_plotly:", problems[0])
            return problems
    else:
        figs = [fig_or_path.to_plotly_json()]
    problems = []
    for f in figs:
        layout = f.get("layout", {})
        for i, tr in enumerate(f.get("data", [])):
            name = tr.get("name") or f"trace {i}"
            x = _decode(tr.get("x"))
            y = _decode(tr.get("y"))
            n = len(x) if x is not None else (len(y) if y is not None else None)
            cd = _decode(tr.get("customdata"))
            ht = tr.get("hovertemplate") or ""
            if cd is not None and n is not None:
                rows = len(cd)
                if rows != n:
                    problems.append(f"{name}: customdata has {rows} row(s) for {n} points; it needs one row per point")
                width = None
                if rows:
                    first = cd[0]
                    width = len(first) if hasattr(first, "__len__") and not isinstance(first, str) else 1
                used = [int(k) for k in re.findall(r"customdata\[(\d+)\]", ht)]
                if used and width is not None and max(used) >= width:
                    problems.append(f"{name}: hovertemplate uses customdata[{max(used)}] but each row has {width} value(s)")
            elif "customdata[" in ht:
                problems.append(f"{name}: hovertemplate uses customdata but the trace has none")
        titles = " ".join([_title_text(layout.get("title"))] +
                          [_title_text(a.get("text")) for a in layout.get("annotations", []) if isinstance(a, dict)])
        for key, ax in layout.items():
            if not re.fullmatch(r"[xy]axis\d*", key) or not isinstance(ax, dict):
                continue
            atitle = _title_text(ax.get("title"))
            is_log = ax.get("type") == "log"
            says_log = "log" in atitle.lower() and "log10" not in atitle.lower()
            if says_log and not is_log:
                problems.append(f"{key}: title {atitle!r} says log but the axis is linear")
        if "log scale" in titles.lower() and not any(
                isinstance(a, dict) and a.get("type") == "log" for k, a in layout.items() if re.fullmatch(r"[xy]axis\d*", k)):
            problems.append("a title says 'log scale' but no axis has type='log'")
    if verbose:
        print("check_plotly:", "OK" if not problems else f"{len(problems)} problem(s)")
        for p in problems:
            print("  -", p)
    return problems


if __name__ == "__main__":
    import sys
    bad = check_plotly(sys.argv[1])
    sys.exit(1 if bad else 0)
