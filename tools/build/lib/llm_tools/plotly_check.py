"""Check a Plotly figure (or a saved HTML file) for the hover and axis bugs seen in the benchmark.

check_plotly(fig_or_html_path) returns a list of problem strings and prints them:
  - customdata that is not one row per point (hover shows data for the first point only)
  - hovertemplate asking for customdata[k] when rows have fewer than k+1 values
  - a title that says "log" while the axis is linear (or the reverse)
  - animations: slider steps or buttons pointing to frames that do not exist, frames that
    update the wrong number of traces, animated axes without a fixed range
  - very large files, and huge non-WebGL scatter traces (slow in the browser)
"""
import base64
import json
import os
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
        if not (isinstance(parts[1], list) and isinstance(parts[2], dict)):
            continue
        fig = {"data": parts[1], "layout": parts[2]}
        # frames are added right after newPlot: Plotly.addFrames('id', [...])
        nxt = s.find("Plotly.newPlot(", i)
        k = s.find("Plotly.addFrames(", i, nxt if nxt != -1 else len(s))
        if k != -1:
            b = s.find("[", k)
            try:
                frames, _ = dec.raw_decode(s, b)
                if isinstance(frames, list):
                    fig["frames"] = frames
            except json.JSONDecodeError:
                pass
        figs.append(fig)
    return figs


def _axis_key(ref, letter):
    """'x' -> 'xaxis', 'x3' -> 'xaxis3' (trace references to layout keys)."""
    ref = ref or letter
    return f"{letter}axis{ref[1:]}"


def _check_animation(f, problems):
    frames = f.get("frames") or []
    layout = f.get("layout", {})
    data = f.get("data", [])
    names = [fr.get("name") for fr in frames if isinstance(fr, dict)]
    nameset = {str(n) for n in names if n is not None}
    if len(nameset) < len([n for n in names if n is not None]):
        problems.append("animation: some frames share the same name; the slider can only reach one of them")

    def targets(args):
        if not args:
            return []
        first = args[0]
        if first is None:
            return []
        if isinstance(first, str):
            return [first]
        if isinstance(first, list):
            return [x for x in first if x is not None]
        return []

    for si, sl in enumerate(layout.get("sliders", []) or []):
        steps = sl.get("steps", []) or []
        missing = [str(t) for st in steps if st.get("method") == "animate"
                   for t in targets(st.get("args")) if str(t) not in nameset]
        if missing:
            problems.append(f"animation: slider {si} points to {len(missing)} frame name(s) that do not exist "
                            f"(e.g. {missing[0]!r})")
        if frames and steps and len(steps) != len(frames) and all(st.get("method") == "animate" for st in steps):
            problems.append(f"animation: slider {si} has {len(steps)} steps for {len(frames)} frames "
                            "(some frames cannot be reached, or steps repeat)")
    for menu in layout.get("updatemenus", []) or []:
        for btn in menu.get("buttons", []) or []:
            if btn.get("method") != "animate":
                continue
            for t in targets(btn.get("args")):
                if str(t) not in nameset:
                    problems.append(f"animation: button {btn.get('label')!r} points to missing frame {t!r}")
    if not frames:
        return

    animated = set()
    for fi, fr in enumerate(frames):
        fdata = fr.get("data", []) or []
        tr = fr.get("traces")
        if tr is None:
            tr = list(range(len(fdata)))
        if len(tr) != len(fdata):
            problems.append(f"animation: frame {fr.get('name', fi)!r} lists {len(tr)} trace index(es) "
                            f"but has {len(fdata)} data entries")
        bad = [t for t in tr if not (0 <= int(t) < len(data))]
        if bad:
            problems.append(f"animation: frame {fr.get('name', fi)!r} updates trace {bad[0]} that does not exist")
        animated.update(int(t) for t in tr if 0 <= int(t) < len(data))
        flay = fr.get("layout") or {}
        for key in flay:
            if re.fullmatch(r"[xy]axis\d*", key) and isinstance(flay[key], dict) and "range" in flay[key]:
                problems.append(f"animation: frame {fr.get('name', fi)!r} changes the range of {key}")
                break
    for t in sorted(animated):
        trace = data[t]
        for letter in "xy":
            key = _axis_key(trace.get(f"{letter}axis"), letter)
            ax = layout.get(key, {}) or {}
            fixed = ax.get("range") is not None and ax.get("autorange") in (None, False)
            if not fixed:
                nm = trace.get("name") or f"trace {t}"
                problems.append(f"animation: {key} of animated trace {nm!r} has no fixed range; "
                                "it will rescale between frames (set range=[...])")
    # de-duplicate axis messages (several traces can share one axis)
    seen, uniq = set(), []
    for msg in problems:
        k = msg.split(" of animated trace")[0] if "has no fixed range" in msg else msg
        if k not in seen:
            seen.add(k)
            uniq.append(msg)
    problems[:] = uniq


def _title_text(t):
    if isinstance(t, dict):
        return t.get("text") or ""
    return t or ""


def check_plotly(fig_or_path, verbose=True, max_mb=20, max_svg_points=100_000):
    size_problems = []
    if isinstance(fig_or_path, str):
        mb = os.path.getsize(fig_or_path) / 1e6
        if mb > max_mb:
            size_problems.append(f"file is {mb:.1f} MB (over {max_mb} MB): slow to open; round values, "
                                 "drop duplicate points or use include_plotlyjs='cdn' if internet is allowed")
        figs = _figures_from_html(fig_or_path)
        if not figs:
            problems = ["could not find a Plotly figure in the HTML"]
            if verbose:
                print("check_plotly:", problems[0])
            return problems
    else:
        figs = [fig_or_path.to_plotly_json()]
    problems = list(size_problems)
    for f in figs:
        layout = f.get("layout", {})
        for i, tr in enumerate(f.get("data", [])):
            name = tr.get("name") or f"trace {i}"
            x = _decode(tr.get("x"))
            y = _decode(tr.get("y"))
            n = len(x) if x is not None else (len(y) if y is not None else None)
            if tr.get("type", "scatter") == "scatter" and n is not None and n > max_svg_points:
                problems.append(f"{name}: {n:,} points in a normal Scatter trace; use go.Scattergl for speed")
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
        _check_animation(f, problems)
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
