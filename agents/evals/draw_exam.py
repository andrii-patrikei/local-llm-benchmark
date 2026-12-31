"""Who draws better, Muse or Nano? Six pictures from the data of the seven hard tasks (seven_exam.py).

  centres      16,365 centres of period 15 over the Mandelbrot set
  orbits       the periodic points of the Henon map, coloured by period
  discs        6000 overlapping discs
  recurrence   a recurrence plot
  energies     six states of a quantum particle
  ship         a deep zoom into the Burning Ship

Both get the same data and the same text, and write one plot.py for each picture. Both can look at their own pictures. Then
  1. plain code runs plot.py again and reads the figure: is every number at the place where the axes say it is, the right way up, everything there, everything named?
  2. Andrii picks the nicer one of each pair without knowing who made it.

  bash plots.sh check                    # first, no model: does the test accept right pictures and notice planted mistakes?
  bash plots.sh muse                     # Muse on xhigh
  bash plots.sh nano                     # Nano on max
  bash plots.sh report                   # the tables, and the pairs A | B in runs/draw_exam/pairs/
  bash plots.sh pick A B A = B A         # the nicer one of each pair, in the order above, = for equally nice. Then it says who is who

60 tool calls and 85,000 tokens for one chat. Results: results/evals/draw_v1/

Rules, fixed on Dec 30 before the first run:
- A picture is right if nothing is wrong with its numbers. Missing names and layout problems are counted as small flaws.
- One try for each picture, so only a large difference means something: one model draws better if it has at least 3 right pictures more. Else no difference shown.
- The nicer one: a model wins if it is picked at least 5 of 6 times (by luck one of the two gets that about 1 in 5 times, so it is only a hint). Else no difference shown.
"""
import argparse
import datetime as dt
import glob
import json
import os
import random
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, HERE]
import sandbox  # noqa: E402
from builder import Workshop, build, picture_size  # noqa: E402
from hard_exam import read_record, save_record  # noqa: E402

PLACE = os.path.join(HERE, "draw_tasks")
RUNS = os.path.join(AGENTS, "runs", "draw_exam")
OUT = os.path.join(AGENTS, "results", "evals", "draw_v1")
STEPS, CONTEXT, LIMIT = 60, 85000, 300
TASKS = ["centres", "orbits", "discs", "recurrence", "energies", "ship"]


def read(name):
    with open(os.path.join(PLACE, name), encoding="utf-8") as f:
        return f.read()


def data():
    with np.load(os.path.join(PLACE, "data.npz")) as f:
        return {k: f[k] for k in f.files}


D = data()


def texts():
    out = {}
    for part in re.split(r"^# ", read("tasks.md"), flags=re.M)[1:]:
        name, body = part.split("\n", 1)
        out[name.strip()] = body.strip() + "\n" + read("rules.md").replace("{task}", name.strip())
    return out


def fill(folder, task):
    """The data files of a task"""
    def table(name, head, rows, form):
        with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(head + "\n" + "".join(form.format(*r) + "\n" for r in rows))
    if task == "centres":
        table("centres.csv", "real,imag", D["centres"], "{:.17g},{:.17g}")
    elif task == "orbits":
        table("orbits.csv", "period,x,y", D["orbits"], "{:.0f},{:.15g},{:.15g}")
    elif task == "discs":
        table("discs.csv", "x,y,r", D["discs"], "{:.17g},{:.17g},{:.17g}")
    elif task == "recurrence":
        table("signal.csv", "i,s", enumerate(D["signal"], 2000), "{},{}")
    elif task == "energies":
        np.save(os.path.join(folder, "states.npy"), D["states"])
        table("energies.csv", "n,energy", enumerate(D["energies"]), "{},{:.6f}")
    else:
        np.save(os.path.join(folder, "ship.npy"), D["ship"])


def disc_grid():
    g = np.zeros((1000, 1000), int)
    for x, y, r in D["discs"]:
        a, b, c, d = max(0, int(x - r) - 1), min(1000, int(x + r) + 2), max(0, int(y - r) - 1), min(1000, int(y + r) + 2)
        yy, xx = np.mgrid[c:d, a:b] + .5
        g[c:d, a:b] += (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    return g


def right_grids(task):
    """[(values, x of the columns, y of the rows)] as they have to be drawn"""
    if task == "discs":
        return [(disc_grid(), np.arange(1000) + .5, np.arange(1000) + .5)]
    if task == "recurrence":
        s, i = D["signal"].astype(int), np.arange(1000)
        return [(np.max([abs(s[i + t][:, None] - s[i + t]) for t in (0, 7, 14)], axis=0), i + 2000., i + 2000.)]
    if task == "energies":
        x = -8 + .08 * np.arange(201)
        return [(a, x, x) for a in D["states"]]
    return [(D["ship"].astype(int), (np.arange(1800) - 900) / 900, (np.arange(1200) - 600) / 900)]


# what is wrong with a picture ----------------------------------------------------------------
def same_order(right, shown):
    """Do larger numbers always get larger shown numbers (or always smaller ones)? Equal numbers have to look equal."""
    ok = np.isfinite(shown)
    if ok.mean() < .4:
        return "more than half of the cells are empty"
    a, b = right[ok].astype(float), shown[ok].astype(float)
    span = b.max() - b.min()
    if not span:
        return "all cells have the same value"
    values, group = np.unique(a, return_inverse=True)
    if len(values) < 5000:                                           # whole numbers: every number has one shown value
        low, high = np.full(len(values), np.inf), np.full(len(values), -np.inf)
        np.minimum.at(low, group, b)
        np.maximum.at(high, group, b)
        if (high - low).max() > 1e-3 * span:
            return "the same number is shown with different values"
        line = low
    else:
        line = b[np.argsort(a, kind="stable")]
    step = np.diff(line)
    if min((-step).max(), step.max()) > 1e-3 * span:
        return "larger and smaller are mixed up"
    return "" if len(np.unique(np.round((line - line.min()) / span, 3))) >= 5 else "fewer than 5 steps of the values are left"


def at_place(axis, right, what):
    """The order of the shown rows or columns, or a text that says what is wrong"""
    order, cell = np.argsort(axis), right[1] - right[0]
    off = axis[order] - right
    if abs(off).max() <= .1 * cell:
        return order, ""
    if abs(off - off.mean()).max() <= .1 * cell:
        return order, f"shifted by {off.mean() / cell:.2f} cells on the {what} axis"
    return order, f"wrong size on the {what} axis: from {axis.min():.5g} to {axis.max():.5g}, right is {right[0]:.5g} to {right[-1]:.5g}"


def judge_grid(shown, right):
    (A, x, y, _), (R, rx, ry) = shown, right
    if A.shape != R.shape:
        return [f"the grid has {A.shape[0]} x {A.shape[1]} cells, right is {R.shape[0]} x {R.shape[1]}"]
    (kx, bad_x), (ky, bad_y) = at_place(x, rx, "x"), at_place(y, ry, "y")
    A = A[np.ix_(ky, kx)]
    wrong = same_order(R, A)
    if wrong:
        for name, B in (("upside down", A[::-1]), ("left and right are changed", A[:, ::-1]), ("turned by half", A[::-1, ::-1]), *([("rows and columns are changed", A.T)] if R.shape[0] == R.shape[1] else [])):
            if not same_order(R, B):
                wrong = name
                break
    return [t for t in (bad_x, bad_y, wrong) if t]


def in_view(ax, x0, x1, y0, y1, slack):
    """Is everything inside of the axes, and do they grow to the right and upwards?"""
    (a, b), (c, d) = ax["xlim"], ax["ylim"]
    out = [f"the {n} axis runs backwards" for n, p, q in (("x", a, b), ("y", c, d)) if p > q]
    (a, b), (c, d) = sorted((a, b)), sorted((c, d))
    if a > x0 + slack or b < x1 - slack or c > y0 + slack or d < y1 - slack:
        out.append("a part lies outside of the axes")
    return out


def judge(task, folder):
    """(wrong, flaws) of the picture in this folder, two lists of texts"""
    path = os.path.join(folder, "drawn.npz")
    if os.path.islink(path) or not os.path.isfile(path):
        return ["plot.py has not saved a figure"], []
    with np.load(path, allow_pickle=False) as f:
        F = {k: f[k] for k in f.files}
    about = json.loads(str(F["about"]))
    axes, wrong, flaws = about["axes"], [], [f"layout: {p}" for p in about["layout"]]
    real = [(k, a) for k, a in enumerate(axes) if not a["bar"]]
    everywhere = about["everywhere"]
    main, bars = [], [a for a in axes if a["bar"]]
    if task in ("centres", "orbits"):
        right = D["centres"] if task == "centres" else D["orbits"][:, 1:]
        best = max(real, key=lambda t: len(F[f"p{t[0]}"]), default=None)
        if best is None:
            return ["there are no axes"], flaws
        k, a = best
        main = [a]
        P, C = F[f"p{k}"], F[f"c{k}"]
        cell = 1e-9
        have = {}
        for n, q in enumerate(np.round(P / cell).tolist() if len(P) else []):
            if all(map(np.isfinite, q)):
                have[tuple(q)] = n
        near = [next((have[t] for t in ((u + i, v + j) for i in (0, -1, 1) for j in (0, -1, 1)) if t in have), -1) for u, v in np.round(right / cell).tolist()]
        lost = sum(n < 0 for n in near)
        if lost:
            wrong.append(f"{lost:,} of {len(right):,} points are missing")
        wrong += in_view(a, right[:, 0].min(), right[:, 0].max(), right[:, 1].min(), right[:, 1].max(), 1e-9)
        if task == "orbits" and not lost:
            col = {}
            for n, p in zip(near, D["orbits"][:, 0]):
                col.setdefault(int(p), set()).add(tuple(np.round(C[n][:3] * 255).astype(int).tolist()))
            if any(len(v) > 1 for v in col.values()):
                wrong.append("points of the same period have different colours")
            elif len({next(iter(v)) for v in col.values()}) < len(col):
                wrong.append("different periods have the same colour")
            if not bars and not a["legend"] and not about["legend"]:
                flaws.append("nothing explains the colours")
    else:
        shown = [(k, g, a) for k, a in real for g in range(a["grids"])]
        R = right_grids(task)
        big = [(k, g, a) for k, g, a in shown if F[f"g{k}_{g}"].shape == R[0][0].shape]
        if len(big) < len(R):
            what = ", ".join(f"{F[f'g{k}_{g}'].shape[0]} x {F[f'g{k}_{g}'].shape[1]}" for k, g, _ in shown) or "none"
            return [f"{len(big)} of {len(R)} grids with {R[0][0].shape[0]} x {R[0][0].shape[1]} numbers found (there: {what})"], flaws
        for n, right in enumerate(R):
            k, g, a = big[n]
            main.append(a)
            G = [F[f"{c}{k}_{g}"] for c in "gxyr"]
            if task == "ship":                                        # the inside may be empty or have any number, it only needs its own colour
                order = np.argsort(G[2]), np.argsort(G[1])
                inside, C = right[0] == 0, G[3][np.ix_(*order)][:, :, :3].astype(int)
                A = G[0].copy()
                hide = np.empty_like(inside)
                hide[np.ix_(*order)] = inside
                A[hide] = np.nan
                G[0] = A
                bad = judge_grid(G, (right[0], right[1], right[2]))
                if not bad:
                    see = C[inside].mean(0)
                    if abs(C[inside] - see).max() > 3:
                        bad.append("the inside has several colours")
                    elif (abs(C[~inside] - see).max(1) <= 2).any():
                        flaws.append(f"{(abs(C[~inside] - see).max(1) <= 2).mean():.1%} of the counts have the colour of the inside")
            else:
                bad = judge_grid(G, right)
            bad += in_view(a, right[1][0], right[1][-1], right[2][0], right[2][-1], (right[1][1] - right[1][0]) * .1)
            if task == "energies":
                words = " ".join([a["title"], *a["texts"]])
                if f"{D['energies'][n]:.2f}" not in words:
                    bad.append(f"the title has not the energy {D['energies'][n]:.2f}")
                bad = [f"panel {n + 1}: {t}" for t in bad]
            wrong += bad
        if task != "energies":
            if not bars:
                flaws.append("there is no colour bar")
            elif not any(b["x"] or b["y"] or b["title"] for b in bars):
                flaws.append("the colour bar has no name")
    for a in main:
        if abs(a["unit"][0] / a["unit"][1] - 1) > .02 and task != "orbits":
            wrong.append("one unit is not equally long on both axes")
            break
    if not any(a["title"] for _, a in real) and not any(everywhere):
        flaws.append("there is no title")
    for n, name in (("x", "_supxlabel"), ("y", "_supylabel")):
        if not any(a[n] for a in main) and not everywhere[-2 if n == "x" else -1]:
            flaws.append(f"the {n} axis has no name")
    return wrong, flaws


def test(text, folder, task, mode):
    """Runs plot.py in a folder with only the data"""
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    out = {"solved": False, "wrong": [], "flaws": [], "seconds": None}
    if not text:
        out["wrong"] = ["there is no plot.py"]
        return out
    fill(folder, task)
    for name, t in (("plot.py", text), ("read_figure.py", read("read_figure.py"))):
        with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(t)
    rc, _, err, info = Workshop(folder, mode, timeout=LIMIT, ram_gb=3, threads=4).command("python3 read_figure.py", niceness=0)
    out["seconds"] = info["seconds"]
    if rc != 0:
        out["wrong"] = [(err.strip()[-200:] or f"exit code {rc}").replace(folder + os.sep, "")]
        return out
    out["wrong"], out["flaws"] = judge(task, folder)
    path = os.path.join(folder, task + ".png")
    size = None
    if os.path.isfile(path) and not os.path.islink(path):
        with open(path, "rb") as f:
            size = picture_size(f.read())
    if size is None:
        out["wrong"].append(f"there is no {task}.png")
    elif not 990 <= size[0] <= 1210 or size[1] > 1210:
        out["flaws"].append(f"the picture has {size[0]} x {size[1]} pixels")
    out["solved"] = not out["wrong"]
    return out


# the tables ----------------------------------------------------------------------------------
def records():
    out = {}
    for path in sorted(glob.glob(os.path.join(RUNS, "*_*", "*", "record.json"))):
        r = read_record(os.path.dirname(path))
        out.setdefault(r["who"], {})[r["task"]] = r
    return out


def two(R):
    """The two models, Muse first"""
    return sorted(R, key=lambda w: not w.startswith("Muse"))[:2]


def sides(R):
    """{task: (who is A, who is B)}, drawn once and then kept"""
    path = os.path.join(RUNS, "sides.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    out = {t: random.SystemRandom().sample(two(R), 2) for t in TASKS}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


def pairs(R):
    """One picture A | B for each task that both have drawn"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if len(R) < 2:
        return
    place = os.path.join(RUNS, "pairs")
    os.makedirs(place, exist_ok=True)
    for n, (t, who) in enumerate(sides(R).items(), 1):
        if not all(t in R[w] for w in who):
            continue
        f, axes = plt.subplots(1, 2, figsize=(22, 11.5), facecolor="#808080")
        for ax, w, name in zip(axes, who, "AB"):
            path = os.path.join(RUNS, w, t, t + ".png")
            ax.axis("off")
            ax.set_title(name, fontsize=34, color="white")
            if os.path.isfile(path):
                ax.imshow(plt.imread(path))
            else:
                ax.text(.5, .5, "no picture", ha="center", fontsize=30, color="white")
        f.subplots_adjust(.01, .01, .99, .93, .02)
        f.savefig(os.path.join(place, f"{n}_{t}.png"), dpi=100)
        plt.close(f)


def report():
    R = records()
    if not R:
        return "Nothing is there yet.\n"
    who = two(R)
    L = ["# Who draws better?", "", "How it works and the rules: [draw_exam.py](../../../evals/draw_exam.py)", "", "| Picture | " + " | ".join(w.replace("_", " ") for w in who) + " |", "|---|" + "---|" * len(who)]
    for t in TASKS:
        cells = []
        for w in who:
            r = R[w].get(t)
            cells.append("-" if r is None else ("right" if r["test"]["solved"] else "**WRONG**") + (f", {len(r['test']['flaws'])} small flaws" if r["test"]["flaws"] else ""))
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    good = {w: sum(r["test"]["solved"] for r in R[w].values()) for w in who}
    L.append("| **Right** | " + " | ".join(f"{good[w]} of {len(R[w])}" for w in who) + " |")
    for name, f, form in (("Minutes for one picture", lambda r: r["seconds"] / 60, "{:.0f}"), ("Tokens for one picture", lambda r: r["tokens"], "{:,.0f}"), ("Looks at its own picture", lambda r: r["looks"], "{:.0f}")):
        L.append(f"| {name} (middle) | " + " | ".join(form.format(np.median([f(r) for r in R[w].values()])) for w in who) + " |")
    notes = [f"- {w.split('_')[0]}, {t}: " + ("**" + "; ".join(r["test"]["wrong"]) + "**. " if r["test"]["wrong"] else "") + "; ".join(r["test"]["flaws"]) + ("" if r["end"] == "finish" else f" (stopped by the {r['end']})")
             for w in who for t, r in R[w].items() if r["test"]["wrong"] or r["test"]["flaws"] or r["end"] != "finish"]
    if notes:
        L += ["", "What plain code has found:", "", *[n.replace("\n", " ")[:600] for n in notes]]
    L.append("")
    if len(who) == 2 and all(len(R[w]) == len(TASKS) for w in who):
        d = good[who[0]] - good[who[1]]
        L.append(f"**{who[0 if d > 0 else 1].split('_')[0]} draws better.**" if abs(d) >= 3 else "**The numbers: no difference shown.**")
        path = os.path.join(RUNS, "picks.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                P = json.load(f)
            n = {w: sum(v == w for v in P.values()) for w in who}
            best = next((w for w in who if n[w] >= 5), None)
            L += ["", "The nicer one, picked by Andrii without knowing who made it: " + ", ".join(f"{t} {v.split('_')[0]}" for t, v in P.items()) + ".",
                  "", f"**{n[who[0]]} for {who[0].split('_')[0]}, {n[who[1]]} for {who[1].split('_')[0]}: " + (f"{best.split('_')[0]} draws nicer.**" if best else "no difference shown.**")]
    else:
        L.append("Not finished, so no verdict yet.")
    return "\n".join(L) + "\n"


def save(clean):
    R = records()
    for w, X in R.items():
        for t, r in X.items():
            place = os.path.join(OUT, w, t)
            os.makedirs(place, exist_ok=True)
            with open(os.path.join(RUNS, w, t, "transcript.md"), encoding="utf-8") as f:
                chat = f.read()
            for name, text in (("plot.py", r["source"]), ("transcript.md", chat)):
                with open(os.path.join(place, name), "w", encoding="utf-8", newline="\n") as f:
                    f.write(clean(text))
            if os.path.isfile(p := os.path.join(RUNS, w, t, t + ".png")):
                shutil.copy(p, place)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "chats.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(clean(json.dumps({a: b for a, b in r.items() if a != "source"}, ensure_ascii=False)) + "\n" for X in R.values() for r in X.values())
    text = report()
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    pairs(R)
    return text


def check(mode):
    """Right pictures have to pass, planted mistakes have to be noticed."""
    import tempfile
    parts = re.split(r"^#### (.+)\n", read("check_plots.py"), flags=re.M)
    head, good = parts[0], dict(zip(parts[1::2], parts[2::2]))
    mistakes = json.loads(read("mistakes.json"))
    bad = 0
    with tempfile.TemporaryDirectory() as t:
        for task in TASKS:
            for name, old, new in [("right", "", ""), *mistakes[task]]:
                text = head + good[task]
                if old:
                    assert text.count(old) == 1, (task, name, text.count(old))
                    text = text.replace(old, new)
                r = test(text, os.path.join(t, task), task, mode)
                ok = (r["solved"] and not r["flaws"]) if name == "right" else not r["solved"] if not name.startswith("flaw") else r["solved"] and bool(r["flaws"])
                ok = ok and "Traceback" not in " ".join(r["wrong"]) and os.path.isfile(os.path.join(t, task, "drawn.npz"))      # a crash is no noticed mistake
                bad += not ok
                print(f"{'ok ' if ok else 'BAD'} {task}, {name}: {'; '.join(r['wrong'] + r['flaws'])[:160] or 'nothing found'}", flush=True)
                if name == "right" and os.environ.get("KEEP"):
                    shutil.copy(os.path.join(t, task, task + ".png"), os.environ["KEEP"])
    print("Send me this output, please." if bad else "All right.")
    return bad


# the models ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["draw", "check", "report", "pick"])
    ap.add_argument("more", nargs="*", help="draw: only these pictures. pick: six times A, B or =")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    from tools.export_runs import clean
    if args.what == "pick":
        R, P = records(), [p.upper() for p in args.more]
        if len(R) < 2 or any(len(R[w]) < len(TASKS) for w in two(R)):
            raise SystemExit("First both models have to draw all six pictures.")
        if len(P) != len(TASKS) or set(P) - {"A", "B", "="}:
            raise SystemExit("Six picks, please: A, B or = for " + ", ".join(TASKS))
        S = sides(R)
        with open(os.path.join(RUNS, "picks.json"), "w", encoding="utf-8") as f:
            json.dump({t: "equal" if p == "=" else S[t]["AB".index(p)] for t, p in zip(TASKS, P)}, f)
        return print(save(clean))
    if args.what == "report":
        print(save(clean) if records() else report())
        if os.path.isdir(os.path.join(RUNS, "pairs")):
            print(f"The pairs A | B: {os.path.join(RUNS, 'pairs')}\nThen: bash plots.sh pick A B A = B A   (your six picks, in the order of the table)")
        return None
    mode, _ = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))
    if mode != "bwrap":
        raise SystemExit("This runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    if args.what == "check":
        sys.exit(1 if check(mode) else 0)
    if unknown := set(args.more) - set(TASKS):
        raise SystemExit(f"There is no picture {', '.join(unknown)}. There are: {', '.join(TASKS)}")
    from llm import load_config
    from step5_agent import code_version
    from step6_ideas import make_model
    model = make_model(load_config(), "coder")
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers on port 8081.")
    if not (info.get("modalities") or {}).get("vision"):
        raise SystemExit("This model was started without eyes. Start it with plots.sh.")
    file, effort = os.path.basename(str(info.get("model_path"))), os.environ["EFFORT"]
    if file.startswith("Nemo"):
        model.sampling, model.extra_body = {}, {"chat_template_kwargs": {"reasoning_effort": effort}}
    who = ("Nano" if file.startswith("Nemo") else file.split("-")[0]) + "_" + effort
    model.client = model.client.with_options(timeout=7200)
    about = {"file": file, "effort": effort, "server": {k: info.get(k) for k in ("build_info", "n_ctx", "total_slots")}, "max_context": CONTEXT, "max_steps": STEPS, "code_version": code_version()}
    T, chosen, base = texts(), args.more or TASKS, os.path.join(RUNS, who)
    with open(os.path.join(AGENTS, "prompts", "builder_v1.md"), encoding="utf-8") as f:
        system = f.read()

    def chat(t):
        folder, started = os.path.join(base, t), time.time()
        work = os.path.join(folder, "work")
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(work)
        fill(work, t)
        r = build(model, system, T[t], Workshop(work, mode, timeout=LIMIT, ram_gb=2, threads=4), os.path.join(folder, "transcript.md"), max_steps=STEPS, max_context=CONTEXT, max_tokens=32768)
        path, text = os.path.join(work, "plot.py"), ""
        if os.path.isfile(path) and not os.path.islink(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        r = {"name": t, "task": t, "who": who, "started": round(started, 1), "date": dt.date.today().isoformat(), **about, **r, "source": text}
        place = os.path.join(folder, "test")
        r["test"] = test(text, place, t, mode)
        if os.path.isfile(p := os.path.join(place, t + ".png")) and not os.path.islink(p):
            shutil.copy(p, folder)
        shutil.rmtree(place, ignore_errors=True)
        save_record(folder, r)
        return r
    todo = [t for t in chosen if read_record(os.path.join(base, t)) is None]
    print(f"{who.replace('_', ' ')} draws {len(chosen)} pictures, {len(chosen) - len(todo)} are done already", flush=True)
    pool = ThreadPoolExecutor(args.jobs)
    try:
        for i, f in enumerate(as_completed([pool.submit(chat, t) for t in todo]), 1):
            r = f.result()
            what = "right" if r["test"]["solved"] else "WRONG, " + "; ".join(r["test"]["wrong"]).replace("\n", " ")[:150]
            print(f"[{i}/{len(todo)}] {r['name']}: {what}, {len(r['test']['flaws'])} small flaws, {r['seconds'] / 60:.0f} min, {r['tokens']:,} tokens, {r['looks']} looks"
                  + ("" if r["end"] == "finish" else f", stopped by the {r['end']}"), flush=True)
    except (KeyboardInterrupt, RuntimeError) as x:
        sandbox.stop_all()
        print(f"\n{'Stopped.' if isinstance(x, KeyboardInterrupt) else 'The server does not answer: ' + str(x)[:300]}\nThe same line goes on with what is missing.", flush=True)
        os._exit(1)
    print("\n" + save(clean))
    print(f"The pictures: {base}")


if __name__ == "__main__":
    main()
