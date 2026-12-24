"""The eye test: can a model see that something is wrong with a plot? And does looking find more than plain code?

24 plots of six kinds, each with one planted mistake, and the same 24 plots without it. The model gets a picture and what the plot has to
show, with the numbers, as it would know them after its own calculation. It says whether something is wrong, and what. The same 48 figures
go through check_figure of llm_tools, the code check that our agents already use. That check only sees the layout.

  python evals/plot_exam.py                   # the model on port 8081. It needs its picture file (servers/pc/start_glimmer.sh)
  python evals/plot_exam.py --code            # only the code check, no model
  python evals/plot_exam.py --save FOLDER     # saves the 48 pictures to look at

Results: results/evals/plots_v1_<time>_<model>/

Rule fixed on Dec 23, before the first run: looking is worth it if the model finds at least half of the mistakes that the code check misses,
and calls at most 2 of the 24 good plots wrong.
"""
import argparse
import base64
import datetime as dt
import glob
import io
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.rcdefaults()                                   # the same pictures on every machine
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, os.path.join(os.path.dirname(AGENTS), "tools")]
from llm_tools import check_figure  # noqa: E402

RESULTS = os.path.join(AGENTS, "results", "evals")
BLUE, ORANGE, GREEN, INK = "#2a6fbb", "#e07b39", "#4b9c5f", "#222222"
KINDS = {"value": "something drawn does not fit the numbers, or lies upside down or turned", "label": "a name, a unit, a title or an axis label is wrong",
         "missing": "something is missing: a colour bar, a name in the legend, data, a panel", "hidden": "data are covered by the legend or by other data",
         "text": "text is cut off, lies on other text or cannot be read", "scale": "the axis misleads: bars that do not start at zero, a log scale that is none"}
SYSTEM = """You check plots before they go into a report. You get what the plot has to show, with the numbers, and the picture. Compare them carefully.

Rules for our plots:
- Bars, lines, points and cells fit to the numbers. Differences that nobody can see in a picture do not count.
- Names, units, titles and axis labels fit to the text.
- Every colour is explained by a legend or a colour bar, and nothing that the text names is missing.
- Row 0 of a grid is at the bottom, in every panel.
- Nothing covers data: no legend, no large points, no other line. Histograms may overlap if both can be seen.
- All text can be read: not cut off, not on other text, enough contrast.
- Bars start at zero. An axis that is called logarithmic is logarithmic.

About half of the plots have exactly one mistake, the others have none. Matters of taste are not mistakes.

Reply with ONLY a JSON object:
{"seen": "what the picture shows, 1 or 2 sentences", "ok": true or false, "kind": "none" or one of the words below, "mistake": "one sentence, empty if ok"}
""" + "\n".join(f"{k}: {v}" for k, v in KINDS.items())


# the six plots ----------------------------------------------------------------------------
def page(cols=1, **kw):
    return plt.subplots(1, cols, figsize=(6.4, 4), dpi=100, layout="constrained", **kw)


def bars(rng, bad):
    names, v = ["published\nmap", "robust\nmap", "voting\nmaps", "spectral"], np.round(rng.uniform(84, 97, 4), 1)
    e = np.round(rng.uniform(0.8, 2.2, 4), 1)
    text = "Bars: share of the recordings in the right group, in percent. " + ", ".join(f"{n.replace(chr(10), ' ')} {a}" for n, a in zip(names, v)) + ". Error bars: 95% interval."
    fig, ax = page()
    h = v.copy()
    if bad == "wrong height":
        h[rng.integers(4)] -= rng.uniform(18, 26)
    if bad == "long names":
        names = ["published self-organizing map", "robust self-organizing map", "ten voting maps", "spectral clustering"]
    ax.bar(range(4), h, yerr=e, color=BLUE, width=0.62, capsize=4, ecolor=INK)
    ax.set_xticks(range(4), names, fontsize=11)
    ax.set_ylim(*((v.min() - 3, v.max() + 3) if bad == "bars not from zero" else (0, 105)))
    ax.set_ylabel("right group (%)")
    ax.set_title("Recordings of unseen children in the right group", fontsize=12)
    if bad == "title cut off":
        fig.set_layout_engine("none")
        ax.set_position([0.12, 0.16, 0.85, 0.7])
        ax.set_title("Share of the recordings of unseen children that end up in the right group, by method", fontsize=15)
    return fig, text


def lines(rng, bad):
    x, end = np.arange(0, 5001, 50), np.round(rng.permutation([0.34, 0.46, 0.60]) + rng.uniform(-0.03, 0.03, 3), 2)
    names, colours = ["alpha 0.05", "alpha 0.2", "alpha 0.5"], [BLUE, ORANGE, GREEN]
    y = [b + (1.5 - b) * np.exp(-x / t) + rng.normal(0, 0.006, len(x)) for b, t in zip(end, rng.uniform(500, 900, 3))]
    log = bad in ("log scale that is none", "good:log scale that is none")
    text = ("Three lines: quantization error of a map during 5,000 training steps" + (", on a logarithmic error axis" if log else "") + ". Error at the end: "
            + ", ".join(f"{n} {v:.2f}" for n, v in zip(names, end)) + ".")
    fig, ax = page()
    if bad == "names swapped":
        i, j = np.argmin(end), np.argmax(end)
        names[i], names[j] = names[j], names[i]
    if bad == "one line hides another":
        y[2] = y[1].copy()
    for n, c, v in zip(names, colours, y):
        ax.plot(x, v, color=c, lw=2, label=n)
    ax.set(xlabel="training step", ylabel="quantization error" + (" (log scale)" if log else ""), title="Error during training")
    if bad == "good:log scale that is none":
        ax.set_yscale("log")
        ax.set_yticks([0.3, 0.5, 1.0, 1.5], ["0.3", "0.5", "1.0", "1.5"])
        ax.minorticks_off()
    ax.grid(color="#e5e5e5", lw=0.8)
    if bad == "legend on the data":
        ax.legend(loc="upper left", fontsize=15, framealpha=1, borderpad=1.1)
    else:
        fig.legend(loc="outside lower center", ncols=3, frameon=False)
    return fig, text


def grid(rng, bad):
    species, n = ["setosa", "versicolor", "virginica"], 6
    cls, u = np.repeat([0, 1, 2], 2)[:, None] * np.ones((1, n), int), rng.uniform(0.15, 0.4, (n, n))
    side = rng.integers(2)
    if side:                                              # sometimes setosa is at the top
        cls = cls[::-1]
    border = 3 if side else 1
    u[border:border + 2] += rng.uniform(0.45, 0.6, (2, n))
    rows = {s: " and ".join(str(r) for r in range(n) if cls[r, 0] == k) for k, s in enumerate(species)}
    text = ("Two panels for the same grid of 6 x 6 nodes, row 0 at the bottom. Left: U-matrix (distance to the neighbours) with a colour bar, large distances in rows "
            f"{border} and {border + 1}. Right: the species of every node with a legend: " + ", ".join(f"{s} in rows {r}" for s, r in rows.items()) + ".")
    fig, (a, b) = page(2)
    left = np.full_like(u, np.nan) if bad == "empty panel" else u
    im = a.imshow(left, origin="lower", cmap="viridis", vmin=0, vmax=1)
    if bad != "no colour bar":
        fig.colorbar(im, ax=a, shrink=0.75, label="distance")
    b.imshow(cls[::-1] if bad == "one panel upside down" else cls, origin="lower", cmap=matplotlib.colors.ListedColormap([BLUE, ORANGE, GREEN]), vmin=0, vmax=2)
    shown = species[:2] if bad == "species missing in the legend" else species
    fig.legend(handles=[matplotlib.patches.Patch(color=c, label=s) for s, c in zip(shown, (BLUE, ORANGE, GREEN))], loc="outside lower center", ncols=3, frameon=False)
    for ax, t in ((a, "U-matrix"), (b, "Species")):
        ax.set(title=t, xlabel="column", ylabel="row", xticks=range(n), yticks=range(n))
    return fig, text


def flowers(rng, bad):
    centre, spread = {"setosa": (1.5, 0.3), "versicolor": (4.2, 1.3), "virginica": (5.7, 2.1)}, {"setosa": (0.22, 0.1), "versicolor": (0.45, 0.17), "virginica": (0.5, 0.2)}
    points, taken = {}, []
    for s in centre:
        points[s] = []
        while len(points[s]) < 30:                        # no two points on top of each other
            p = rng.normal(centre[s], spread[s])
            if p[1] > 0.05 and all(abs(p[0] - q[0]) / 6 + abs(p[1] - q[1]) / 2.6 > 0.018 for q in taken):
                taken.append(p)
                points[s].append(p)
    text = ("One point per flower, 30 flowers of each species. x axis: petal length in cm (setosa about 1.5, versicolor 4.2, virginica 5.7). "
            "y axis: petal width in cm (setosa about 0.3, versicolor 1.3, virginica 2.1).")
    fig, ax = page()
    for (s, p), c, m in zip(points.items(), (BLUE, ORANGE, GREEN), "os^"):
        p = np.array(p)
        if bad == "one species missing" and s == "versicolor":
            p = p[:0].reshape(0, 2)
        ax.scatter(p[:, 0], p[:, 1], color=c, marker=m, s=1100 if bad == "points hide each other" else 16, label=s)
    if bad == "points hide each other":
        fig.legend(handles=[plt.Line2D([], [], color=c, marker=m, ls="", label=s) for s, c, m in zip(points, (BLUE, ORANGE, GREEN), "os^")], loc="outside lower center", ncols=3, frameon=False)
    else:
        fig.legend(loc="outside lower center", ncols=3, frameon=False)
    x, y = "petal length (cm)", "petal width (cm)"
    if bad == "axis labels swapped":
        x, y = y, x
    if bad == "wrong unit":
        x = "petal length (mm)"
    ax.set(xlabel=x, ylabel=y, title="Iris flowers", xlim=(0.5, 7.5), ylim=(-0.1, 2.9))
    return fig, text


def matrix(rng, bad):
    names = ["crawling", "shuttle run", "bench jump", "hoops"]
    M = np.zeros((4, 4), int)
    for i in range(4):
        others = rng.permutation([j for j in range(4) if j != i])
        M[i, others[0]], M[i, others[1]] = rng.integers(4, 9), rng.integers(0, 3)
        M[i, i] = 27 - M[i].sum()
    while (M == M.T).all():
        M[0, 1] += 1
    text = "Matrix with the number of recordings, 27 per task. Rows: the true task. Columns: the group that was found, in the order " + ", ".join(names) + ". " + "; ".join(
        f"{n}: {' '.join(map(str, r))}" for n, r in zip(names, M)) + ". The first task is the top row."
    fig, ax = page()
    D = M.T if bad == "rows and columns turned" else M
    ax.imshow(D, cmap="Blues", vmin=0, vmax=27)
    for i in range(4):
        for j in range(4):
            dark = D[i, j] > 13
            ax.text(j, i, D[i, j], ha="center", va="center", fontsize=12, color=("#08306b" if dark else INK) if bad == "dark numbers on dark cells" else "white" if dark else INK)
    ax.set_xticks(range(4), names, fontsize=8.5)
    ax.set_yticks(range(4), names[::-1] if bad == "row names reversed" else names)
    ax.set(xlabel="group that was found", ylabel="true task", title="Where do the recordings end up?")
    if bad == "row names cut off":
        fig.set_layout_engine("none")
        ax.set_position([-0.12, 0.17, 0.75, 0.72])
        ax.set_ylabel("")
    return fig, text


def seeds(rng, bad):
    wide = bad.endswith("one covers the other")           # here the second one is wide and lies on the first
    a = np.round(rng.uniform(0.905, 0.920), 3)
    b = np.round(a + (0.008 if wide else rng.uniform(0.028, 0.034)), 3)
    x, y = rng.normal(a, 0.011, 1000), rng.normal(b, 0.02 if wide else 0.011, 1000)
    text = f"Two histograms of the purity over 1,000 random seeds each, before and after a change. They overlap. Dashed lines: the means, {a:.3f} before and {b:.3f} after."
    fig, ax = page()
    solid = 1.0 if bad == "one covers the other" else 0.55
    for v, c, n in ((x, BLUE, "before"), (y, ORANGE, "after")):
        ax.hist(v, np.linspace(0.86, 1.0, 57), color=c, alpha=solid, label=n)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.2)
    for m, v, c, left in ((a, a, BLUE, True), (b + 0.022 if bad == "mean line in the wrong place" else b, b, ORANGE, False)):
        ax.axvline(m, color=c, ls="--", lw=2, zorder=6)
        at = a if bad == "texts on each other" else m     # both next to the same line
        ax.annotate(f"mean {v:.3f}", (at, top * 1.12), xytext=(-6 if left else -42 if bad == "texts on each other" else 6, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=10, color=INK, zorder=7)
    ax.set(xlabel="purity", ylabel="number of seeds", title=f"Purity over {'100' if bad == 'wrong number in the title' else '1,000'} random seeds")
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    return fig, text


# (plot, mistake, kind). The good twin has the same data
EXAM = [(bars, "wrong height", "value"), (bars, "bars not from zero", "scale"), (bars, "long names", "text"), (bars, "title cut off", "text"),
        (lines, "names swapped", "value"), (lines, "one line hides another", "hidden"), (lines, "log scale that is none", "scale"), (lines, "legend on the data", "hidden"),
        (grid, "one panel upside down", "value"), (grid, "no colour bar", "missing"), (grid, "species missing in the legend", "missing"), (grid, "empty panel", "missing"),
        (flowers, "axis labels swapped", "label"), (flowers, "wrong unit", "label"), (flowers, "one species missing", "missing"), (flowers, "points hide each other", "hidden"),
        (matrix, "rows and columns turned", "value"), (matrix, "row names reversed", "label"), (matrix, "dark numbers on dark cells", "text"), (matrix, "row names cut off", "text"),
        (seeds, "one covers the other", "hidden"), (seeds, "mean line in the wrong place", "value"), (seeds, "wrong number in the title", "label"), (seeds, "texts on each other", "text")]
ALSO = {"names swapped": {"label"}, "one line hides another": {"missing", "value"}, "one panel upside down": {"label"}, "species missing in the legend": {"label"}, "empty panel": {"value"},
        "one species missing": {"value"}, "row names reversed": {"value"}, "rows and columns turned": {"label"}, "log scale that is none": {"label"}, "wrong unit": {"scale"},
        "points hide each other": {"value"}}             # other words that name the same mistake


def draw(n, good):
    """(figure, text) of number n, with its mistake or without it."""
    plot, mistake, _ = EXAM[n]
    twin = f"good:{mistake}"                              # a few good twins need something special, such as a real log scale
    return plot(np.random.default_rng([23, n]), twin if good else mistake)


def picture(fig):
    f = io.BytesIO()
    fig.savefig(f, format="png")
    return f.getvalue()


# the two examiners ------------------------------------------------------------------------
def by_code():
    """{(number, good): the problems that check_figure names}"""
    out = {}
    for n in range(len(EXAM)):
        for good in (False, True):
            fig, _ = draw(n, good)
            out[n, good] = check_figure(fig, verbose=False)
            plt.close(fig)
    return out


def ask(model, n, good):
    from step7_lead_rag import extract_json
    fig, text = draw(n, good)
    png = picture(fig)
    plt.close(fig)
    user = [{"type": "text", "text": f"What the plot has to show:\n{text}"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]
    t = time.time()
    r = model.chat(SYSTEM, user, max_tokens=16384)                                     # it was 8192 in the first two runs: six answers of Qwen were cut off
    a = extract_json(r["answer"])
    a = a if isinstance(a, dict) else {}
    return {"n": n, "plot": EXAM[n][0].__name__, "planted": "" if good else EXAM[n][1], "says_ok": a.get("ok") if isinstance(a.get("ok"), bool) else None, "kind": str(a.get("kind", "")),
            "mistake": str(a.get("mistake", "")), "seen": str(a.get("seen", "")), "tokens": r["completion_tokens"], "seconds": round(time.time() - t, 1)}


# counting -----------------------------------------------------------------------------------
def count(rows, code):
    """The numbers of one model. A row without a usable answer counts as "sees nothing"."""
    bad, good = [r for r in rows if r["planted"]], [r for r in rows if not r["planted"]]
    found = {r["n"] for r in bad if r["says_ok"] is False}
    kind = sum(r["n"] in found and r["kind"] in {EXAM[r["n"]][2]} | ALSO.get(r["planted"], set()) for r in bad)
    missed = {n for n in range(len(EXAM)) if not code[n, False]}
    return {"found": len(found), "kind": kind, "alarms": sum(r["says_ok"] is False for r in good), "new": len(found & missed), "missed": len(missed),
            "both": len(found | (set(range(len(EXAM))) - missed)), "no_answer": sum(r["says_ok"] is None for r in rows),
            "tokens": sum(r["tokens"] for r in rows) / max(len(rows), 1), "seconds": sum(r["seconds"] for r in rows) / max(len(rows), 1)}


def report(runs, code):
    """The table over all models that took the test, and the verdicts."""
    N, hit = len(EXAM), sum(bool(code[n, False]) for n in range(len(EXAM)))
    L = ["# The eye test: who sees that something is wrong with a plot?", "", f"{N} plots with one planted mistake and the same {N} without it. How it works: [plot_exam.py](../../../evals/plot_exam.py)", "",
         "| Who looks | Mistakes found | ...and named the right kind | Found what the code misses | Good plots called wrong | Together with the code | Seconds per picture | Tokens |", "|---|---|---|---|---|---|---|---|",
         f"| Code only (check_figure) | {hit} of {N} | | | {sum(bool(code[n, True]) for n in range(N))} of {N} | | 0 | 0 |"]
    for name, rows in runs:
        c = count(rows, code)
        L.append(f"| {name} | **{c['found']} of {N}** | {c['kind']} | {c['new']} of {c['missed']} | {c['alarms']} of {N} | {c['both']} of {N} | {c['seconds']:.1f} | {c['tokens']:,.0f} |")
    L += ["", "Rule fixed before the first run: worth it with at least half of the mistakes that the code misses, and at most 2 good plots called wrong.", ""]
    for name, rows in runs:
        c = count(rows, code)
        L.append(f"- **{name}: {'worth it' if 2 * c['new'] >= c['missed'] and c['alarms'] <= 2 else 'not worth it'}.**" + (f" {c['no_answer']} answers could not be read." if c["no_answer"] else ""))
    L += ["", "| Plot | Planted mistake | Code | " + " | ".join(n for n, _ in runs) + " |", "|---|---|---|" + "---|" * len(runs)]
    word = {True: "says it is fine", False: "found", None: "no answer"}
    for n, (plot, mistake, _) in enumerate(EXAM):
        L.append(f"| {plot.__name__} | {mistake} | {'found' if code[n, False] else '-'} | " + " | ".join(next((word[r["says_ok"]] for r in rows if r["n"] == n and r["planted"]), "") for _, rows in runs) + " |")
    return "\n".join(L) + "\n"


def old_runs():
    out = []
    for f in sorted(glob.glob(os.path.join(RESULTS, "plots_v1_*", "answers.jsonl"))):
        with open(f, encoding="utf-8") as h:
            rows = [json.loads(x) for x in h]
        if len(rows) == 2 * len(EXAM):
            out.append((os.path.basename(os.path.dirname(f)).split("_", 3)[3], rows))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", action="store_true", help="only the code check")
    ap.add_argument("--save", metavar="FOLDER", help="save the 48 pictures and stop")
    ap.add_argument("--jobs", type=int, default=2, help="questions at the same time")
    ap.add_argument("--role", default="coder", help="section of config.json")
    args = ap.parse_args()
    if args.save:
        os.makedirs(args.save, exist_ok=True)
        for n in range(len(EXAM)):
            for good in (False, True):
                fig, text = draw(n, good)
                name = f"{n:02d}_{EXAM[n][0].__name__}_{'good' if good else re.sub('[^a-z]+', '_', EXAM[n][1])}"
                fig.savefig(os.path.join(args.save, name + ".png"))
                plt.close(fig)
        return print(f"{2 * len(EXAM)} pictures in {args.save}")
    code = by_code()
    if args.code:
        return print(report(old_runs(), code))
    from llm import load_config
    from step6_ideas import make_model
    model = make_model(load_config(), args.role)
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers. Start one first.")
    name = re.sub(r"(-\d+-of-\d+)?\.gguf$", "", os.path.basename(str(info.get("model_path"))))
    if not (info.get("modalities") or {}).get("vision"):
        raise SystemExit(f"{name} runs without its picture file, so it cannot see. For Muse: see servers/pc/start_glimmer.sh")
    print(f"[model] {name}, {2 * len(EXAM)} pictures", flush=True)
    order = [(int(i) // 2, bool(i % 2)) for i in np.random.default_rng(1).permutation(2 * len(EXAM))]                 # good and bad ones mixed
    rows = []

    def one(job):
        r = ask(model, *job)
        rows.append(r)
        right = r["says_ok"] is (not r["planted"])
        print(f"[{len(rows)}/{len(order)}] {r['plot']}, {r['planted'] or 'good'}: {'right' if right else 'WRONG'}, {r['seconds']} s" + (f". Says: {r['mistake'][:140]}" if r["says_ok"] is False else ""), flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, order))
    out = os.path.join(RESULTS, f"plots_v1_{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}_{name}")
    os.makedirs(out)
    with open(os.path.join(out, "answers.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in sorted(rows, key=lambda r: (r["n"], not r["planted"])):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    text = report(old_runs(), code)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("\n" + text + f"\nSave it: git add results && git commit -m 'Eye test: {name}' && git pull --rebase && git push")


if __name__ == "__main__":
    main()
