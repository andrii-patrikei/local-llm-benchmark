"""The code exam: which local model is the better programmer? The first tests of this repo again, now without a human in the loop.

Two tasks, a self-organizing map (iris) and the Mandelbrot set, each in Python, R, Julia and C++, each tried three times. The model gets
the task, a folder and the tools of builder.py: it writes the program, runs it, looks at its picture and says when it is done. Then plain
code starts every program again in an empty folder, alone on the machine, and compares every number with the right answer. Start and order
of the flowers are given, so all four languages have to find the same map, to the sixth digit. No model gives marks.

  python evals/code_exam.py --check           # first: are all four languages there, and does the test accept the right programs?
  python evals/code_exam.py                   # the model on port 8081. It needs its picture file (servers/pc/start_glimmer.sh)
  python evals/code_exam.py --report          # only the table

exam.sh starts the model, runs this and stops the model again. Ctrl+C ends it, the same line goes on where it stopped. Results: results/evals/code_v1_<model>/

Rule fixed on Dec 23, before the first run: Muse builds in the new pipeline if it solves at least as many programs as Qwen, minus 2
(of 24). Solved means: it runs again, all numbers are right, it stays within the memory, and the picture passes the check.

Since the first run (Dec 24, Muse 24, Qwen 17) the test is stricter: read_picture.py also checks what a map picture really shows. Muse
then has 23, Qwen 16. And the task says what to do when two species are equally frequent, one program of Qwen had read that differently.
"""
import argparse
import csv
import datetime as dt
import functools
import glob
import json
import os
import re
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS]
import sandbox  # noqa: E402
from builder import LLM_TOOLS, Workshop, build  # noqa: E402

sys.path.append(LLM_TOOLS)                                # the sandbox shows this folder to the programs
RESULTS, RUNS, TASKS = os.path.join(AGENTS, "results", "evals"), os.path.join(AGENTS, "runs", "code_exam"), os.path.join(HERE, "code_tasks")
THREADS, LIMIT, N = 4, 120, 2000                          # threads and seconds for one program, width of the Mandelbrot grid
LANGUAGES = {
    "python": ("Python", "py", None, "python3 {0}.py", "Python: NumPy is allowed, but no numba, SciPy or other packages, and no compiled code of your own."),
    "r": ("R", "R", None, "Rscript {0}.R", "R: only the packages that come with R (such as parallel), no Rcpp. R stores matrices column by column, so test the order of rows and "
          "columns on a small pattern first (3 x 4)."),
    "julia": ("Julia", "jl", None, f"julia -t {THREADS} {{0}}.jl", "Julia: only the standard library. Put the loops into functions. Julia stores arrays column by column, so test the "
              "order of rows and columns on a small pattern first (3 x 4)."),
    "cpp": ("C++", "cpp", "g++ -O2 -std=c++17 -Wall -Wextra -fopenmp {0}.cpp -o {0}", "./{0}", "C++: only the standard library and OpenMP. The compiler must not print any warning."),
}
NAMES = {"som": "SOM", "mandelbrot": "Mandelbrot"}


# the right answers -------------------------------------------------------------------------
@functools.cache
def flowers():
    with open(os.path.join(AGENTS, "data", "iris.csv"), encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    X = np.array([[float(v) for v in r[:4]] for r in rows])
    return (X - X.mean(0)) / X.std(0), np.array([r[4] for r in rows])


@functools.cache
def som_answer(k):
    """Start and order of try k, and the map that follows from them."""
    X, species = flowers()
    rng = np.random.default_rng([41, k])
    different = np.unique(X, axis=0, return_index=True)[1]                      # two flowers are the same. As two start nodes they would tie
    start, order = rng.permutation(different)[:40], rng.integers(0, len(X), 10000)
    row, col = np.divmod(np.arange(40), 5)
    far, W, u = (row[:, None] - row) ** 2 + (col[:, None] - col) ** 2, X[start].copy(), np.arange(10000) / 9999
    for i, a, s in zip(order, 0.5 * (0.01 / 0.5) ** u, 3 * (0.5 / 3) ** u):
        d = X[i] - W
        W += (a * np.exp(-far[(d * d).sum(1).argmin()] / (2 * s * s)))[:, None] * d
    D = np.sqrt(((X[:, None] - W) ** 2).sum(2))
    best, second = np.argsort(D, 1, kind="stable")[:, :2].T
    apart = (abs(row[best] - row[second]) > 1) | (abs(col[best] - col[second]) > 1)
    most = sum(np.unique(species[best == b], return_counts=True)[1].max() for b in set(best.tolist()))
    return {"start": start, "order": order, "W": W, "nodes": best, "qe": D.min(1).mean(), "te": apart.mean(), "nodes_used": len(set(best.tolist())), "purity": most / len(X)}


@functools.cache
def mandelbrot_answer():
    """The counts of the full grid. The two large parts that never escape are left out of the loop, that changes nothing."""
    out = np.zeros((N, N), np.uint16)
    for first in range(0, N, 50):
        x, y = np.meshgrid(-2 + 2.5 * np.arange(N) / (N - 1), 1.25 - 2.5 * np.arange(first, min(first + 50, N)) / (N - 1))
        x, y = x.ravel(), y.ravel()
        q, part = (x - 0.25) ** 2 + y * y, np.zeros(x.size, np.uint16)
        left = np.flatnonzero((q * (q + x - 0.25) > 0.25 * y * y) & ((x + 1) ** 2 + y * y > 0.0625))
        x, y = x[left], y[left]
        a, b = np.zeros_like(x), np.zeros_like(x)
        for n in range(1, 1001):
            a, b = a * a - b * b + x, 2 * a * b + y
            stay = a * a + b * b <= 4
            if not stay.all():
                part[left[~stay]] = n
                left, x, y, a, b = left[stay], x[stay], y[stay], a[stay], b[stay]
        out[first:first + 50] = part.reshape(-1, N)
    return out


# the test: plain code, True or a text that says what is wrong ---------------------------------
def table(path):
    """{column: numbers} of a CSV file, with or without quotes and spaces."""
    with open(path, encoding="utf-8-sig") as f:
        rows = [[c.strip().strip('"') for c in r] for r in csv.reader(f) if r]
    return {name: np.array([float(r[i]) for r in rows[1:]]) for i, name in enumerate(rows[0]) if name}


def results(folder):
    with open(os.path.join(folder, "results.json"), encoding="utf-8-sig") as f:
        return json.load(f)


def picture(folder, name):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 50_000_000
    with Image.open(os.path.join(folder, name)) as im:
        return np.asarray(im.convert("RGB"))


def right_map(folder, k):
    t, key = table(os.path.join(folder, "weights.csv")), som_answer(k)
    node = t["node"].astype(int)
    if sorted(node) != list(range(40)) or np.any(t["row"] != node // 5) or np.any(t["col"] != node % 5):
        return "weights.csv does not have the nodes 0 to 39 with their row and column"
    off = np.abs(np.stack([t[f"w{j}"] for j in (1, 2, 3, 4)], 1) - key["W"][node]).max()
    return bool(off < 1e-6) or f"the weights are off by up to {off:.3g}"


def right_nodes(folder, k):
    t = table(os.path.join(folder, "nodes.csv"))
    if sorted(t["flower"]) != list(range(150)):
        return "nodes.csv does not have the flowers 0 to 149"
    wrong = int((t["node"][np.argsort(t["flower"])] != som_answer(k)["nodes"]).sum())
    return wrong == 0 or f"{wrong} of 150 flowers are at another node"


def right_som_numbers(folder, k):
    r, key = results(folder), som_answer(k)
    wrong = [f"{name} is {r[name]}, right is {key[name]:.6g}" for name in ("qe", "te", "nodes_used", "purity") if not abs(float(r[name]) - key[name]) < 1e-4]
    if not 0 <= float(r["max_diff"]) < 1e-6:
        wrong.append(f"its two versions differ by {r['max_diff']}")
    return not wrong or "; ".join(wrong)


def map_picture(folder, k):
    p = picture(folder, "map.png")
    colors = len(np.unique(p.reshape(-1, 3), axis=0))
    if not 700 <= p.shape[1] <= 1300:
        return f"map.png is {p.shape[1]} pixels wide"
    return colors > 60 or f"map.png is almost empty ({colors} colours)"


def right_drawing(folder, k):
    """What read_picture.py has read from the figure: every value at its number, every flower in its cell, the species by name."""
    with open(os.path.join(folder, "drawn.json"), encoding="utf-8") as f:
        drawn = json.load(f)
    key, U, wrong = som_answer(k), np.zeros((8, 5)), []
    W = key["W"].reshape(8, 5, 4)
    for r, c in np.ndindex(8, 5):
        near = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        U[r, c] = np.mean([np.linalg.norm(W[r, c] - W[q]) for q in near if 0 <= q[0] < 8 and 0 <= q[1] < 5])
    for name, right in (("U-matrix", U), ("petal length", W[:, :, 2])) if drawn["maps"] else ():
        if not any(np.allclose(np.array(m, float), right, atol=1e-6) for m in drawn["maps"]):
            wrong.append(f"{name}: wrong values, or the cells do not fit the numbers on the axes")
    if len(drawn["flowers"]) == 150:
        x, y = np.array(drawn["flowers"]).T
        cell = np.where((abs(x - 2) < 2.5) & (abs(y - 3.5) < 4), np.floor(y + 0.5) * 5 + np.floor(x + 0.5), -1)
        if sorted(cell) != sorted(key["nodes"]):
            wrong.append("flowers are drawn at a wrong node")
    missing = [s for s in sorted(set(flowers()[1])) if not any(s in t for t in drawn["texts"])]
    if missing:
        wrong.append(f"the picture does not name {', '.join(missing)}")
    return not wrong or "; ".join(wrong)


def right_counts(folder, k):
    c = np.fromfile(os.path.join(folder, "counts.bin"), "<u2")
    if c.size != N * N:
        return f"counts.bin has {c.size} numbers"
    same = float((c.reshape(N, N) == mandelbrot_answer()).mean())               # right programs differ in less than 0.0001 of the points, by rounding
    return same >= 0.9997 or f"{100 * (1 - same):.2f} % of the counts are wrong"


def right_area(folder, k):
    r, area = results(folder), float((mandelbrot_answer() == 0).mean() * 6.25)
    return (abs(float(r["area"]) - area) < 0.001 and float(r["seconds"]) > 0) or f"area {r['area']}, right is {area:.4f}, seconds {r['seconds']}"


def set_picture(folder, k):
    p, C = picture(folder, "mandelbrot.png").astype(int), mandelbrot_answer()
    if p.shape != (N, N, 3):
        return f"mandelbrot.png has {p.shape[1]} x {p.shape[0]} pixels"
    dark = p.max(2) < 30
    inside, turned = float(dark[C == 0].mean()), float(dark[C.T == 0].mean())
    if inside < 0.99:
        return f"{100 * inside:.0f} % of the set are black" + (", the picture lies on its side" if turned > 0.99 else "")
    colors = np.array([np.median(p[C == n], 0) for n in (3, 10, 30, 100)])
    near = min(np.linalg.norm(a - b) for i, a in enumerate(colors) for b in colors[:i])
    return bool(near >= 25) or f"two of the counts 3, 10, 30 and 100 have almost the same colour (distance {near:.0f} of 442)"


TESTS = {"som": [("map", right_map), ("nodes", right_nodes), ("numbers", right_som_numbers), ("picture", map_picture), ("drawing", right_drawing)],
         "mandelbrot": [("counts", right_counts), ("numbers", right_area), ("picture", set_picture)]}


# one try -------------------------------------------------------------------------------------
def commands(task, lang):
    """[(name of the step, command)], the same for the model and for the test."""
    _, _, compile_, go, _ = LANGUAGES[lang]
    return [(n, c.format(task)) for n, c in (("compile", compile_), ("program", go), ("picture", "python3 plot.py")) if c]


def fill(folder, task, k):
    """An empty folder with the input files of try k."""
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    if task == "som":
        shutil.copy(os.path.join(AGENTS, "data", "iris.csv"), folder)
        for name in ("start", "order"):
            with open(os.path.join(folder, name + ".csv"), "w", encoding="utf-8", newline="\n") as f:
                f.write("flower\n" + "".join(f"{i}\n" for i in som_answer(k)[name]))


def task_text(task, lang):
    language, ending, _, _, note = LANGUAGES[lang]
    with open(os.path.join(TASKS, task + ".md"), encoding="utf-8") as f:
        text = f.read()
    for name, value in (("language", language), ("file", f"{task}.{ending}"), ("note", note), ("threads", str(THREADS)), ("limit", str(LIMIT)),
                        ("commands", "\n".join("  " + c for _, c in commands(task, lang)))):
        text = text.replace("{" + name + "}", value)
    return text


def source_files(work, task, lang):
    """The two files that count. A link that a program has made does not."""
    out = {}
    for name in (f"{task}.{LANGUAGES[lang][1]}", "plot.py"):
        path = os.path.join(work, name)
        if os.path.isfile(path) and not os.path.islink(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                out[name] = f.read()
    return out


def test(sources, folder, task, lang, k, mode):
    """Runs the two files in an empty folder and checks what comes out. Nothing of the first work is there."""
    fill(folder, task, k)
    for name, text in sources.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    shop, out = Workshop(folder, mode, timeout=LIMIT, ram_gb=2, threads=THREADS), {"checks": {}, "program_seconds": None, "peak_mb": None, "warnings": 0}
    cores = f"taskset -c 0-{min(THREADS, os.cpu_count() or 1) - 1} "             # a program that starts more threads gets no more of the processor
    for step, command in commands(task, lang):
        rc, _, err, info = shop.command((cores if step == "program" else "") + command, niceness=0)
        if step == "compile":
            out["warnings"] = err.count("warning:")
        if step == "program":
            out["program_seconds"], out["peak_mb"] = info["seconds"], info["peak_mb"]
        if rc != 0:
            out["checks"]["runs"] = f"{command}: {'exit code ' + str(rc) if rc is not None else 'stopped'}. {err.replace(folder + os.sep, '').strip()[-300:]}"
            break
    else:
        out["checks"]["runs"] = True
        if task == "som":
            shutil.copy(os.path.join(TASKS, "read_picture.py"), folder)
            shop.command("python3 read_picture.py")
    if out["program_seconds"] is not None and task == "mandelbrot":
        out["checks"]["memory"] = out["peak_mb"] < 1024 or f"{out['peak_mb']:.0f} MB"
    for name, check in TESTS[task]:
        try:
            out["checks"][name] = check(folder, k)
        except Exception as e:                            # a file is missing or cannot be read
            out["checks"][name] = f"{type(e).__name__}: {str(e)[:200]}".replace(folder + os.sep, "")
    out["solved"] = all(v is True for v in out["checks"].values())
    return out


def small_picture(folder, task, path):
    """A copy for git, to compare the pictures later without knowing whose they are."""
    from PIL import Image
    source = os.path.join(folder, "map.png" if task == "som" else "mandelbrot.png")
    if os.path.isfile(source) and not os.path.islink(source):
        with Image.open(source) as im:
            im = im.convert("RGB")
            im.thumbnail((1000, 1000) if task == "som" else (500, 500))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            im.save(path, quality=85)


# the table -----------------------------------------------------------------------------------
def numbers_right(r):
    return all(v is True for name, v in r["test"]["checks"].items() if name not in ("picture", "drawing"))


def busy(rows):
    """Minutes in which at least one of the tries was at work."""
    total, end = 0.0, 0.0
    for a, b in sorted((r["started"], r["started"] + r["seconds"]) for r in rows):
        total, end = total + max(0.0, b - max(a, end)), max(end, b)
    return total / 60


def middle(values, form="{:,.0f}"):
    values = [v for v in values if v is not None]
    return form.format(statistics.median(values)) if values else "-"


def report(runs):
    """runs: [(model, rows)]. One column for each model."""
    def line(name, f):
        return f"| {name} | " + " | ".join(str(f(rows)) for _, rows in runs) + " |"

    def share(rows, good):
        return f"{sum(map(good, rows))} of {len(rows)}"
    L = ["# The code exam: which local model is the better programmer?", "", "The same two tasks in four languages, checked by plain code. How it works: [code_exam.py](../../../evals/code_exam.py)", "",
         "| | " + " | ".join(name for name, _ in runs) + " |", "|---|" + "---|" * len(runs),
         line("**Solved: everything right**", lambda R: f"**{share(R, lambda r: r['test']['solved'])}**"),
         line("All numbers right", lambda R: share(R, numbers_right))]
    for lang, (name, *_) in LANGUAGES.items():
        L.append(line(f"Solved in {name}", lambda R: share([r for r in R if r["lang"] == lang], lambda r: r["test"]["solved"])))
    for task, name in NAMES.items():
        L.append(line(f"Solved: {name}", lambda R: share([r for r in R if r["task"] == task], lambda r: r["test"]["solved"])))
    L += [line("Minutes until one program was done (middle of all)", lambda R: middle([r["seconds"] / 60 for r in R], "{:.1f}")),
          line("Minutes for all of them, several at the same time", lambda R: f"{busy(R):.0f}"),
          line("Tokens for one program (middle of all)", lambda R: middle([r["tokens"] for r in R])),
          line("Tokens per second in one chat", lambda R: middle([r["tokens"] / r["model_seconds"] for r in R if r["model_seconds"]])),
          line("Commands that failed, for each program", lambda R: f"{statistics.mean(r['failed_runs'] for r in R):.1f}"),
          line("Looks at pictures, for each program", lambda R: f"{statistics.mean(r['looks'] for r in R):.1f}"),
          line("Stopped by the limit of tool calls or tokens", lambda R: sum(r["end"] != "finish" for r in R)),
          line("C++ programs with compiler warnings", lambda R: sum(r["test"]["warnings"] > 0 for r in R)),
          "", "How fast are the programs? Seconds, the middle of the programs with right numbers, each alone on the machine with "
          f"{THREADS} threads. In brackets the largest memory in MB.", "", "| Program | " + " | ".join(name for name, _ in runs) + " |", "|---|" + "---|" * len(runs)]
    for task, name in NAMES.items():
        for lang, (language, *_) in LANGUAGES.items():
            def speed(R):
                good = [r["test"] for r in R if (r["task"], r["lang"]) == (task, lang) and numbers_right(r)]
                return f"{middle([t['program_seconds'] for t in good], '{:.2f}')} ({middle([t['peak_mb'] for t in good if t['peak_mb'] >= 1])})" if good else "-"
            L.append(line(f"{name}, {language}", speed))
    L += ["", "What went wrong:", ""]
    for name, rows in runs:
        for r in sorted((r for r in rows if not r["test"]["solved"]), key=lambda r: r["name"]):
            L.append(f"- {name}, {r['name']}: " + "; ".join(f"{k}: {v}" for k, v in r["test"]["checks"].items() if v is not True).replace("\n", " ")[:600])
    if L[-1] == "":
        L.append("- nothing")
    done = {name.lower()[:4]: (len(rows), sum(r["test"]["solved"] for r in rows)) for name, rows in runs}
    (n, muse), (m, qwen) = done.get("muse", (0, 0)), done.get("qwen", (0, 0))
    L += ["", "Rule fixed before the first run: Muse builds in the new pipeline if it solves at least as many programs as Qwen, minus 2 of 24."]
    if n == m >= 24:
        L += ["", f"**Muse solved {muse}, Qwen {qwen} of {n}: {'Muse' if muse >= qwen - n // 12 else 'Qwen'} builds.**"]
    return "\n".join(L) + "\n"


def saved_runs():
    out = []
    for f in sorted(glob.glob(os.path.join(RESULTS, "code_v1_*", "tries.jsonl"))):
        with open(f, encoding="utf-8") as h:
            out.append((os.path.basename(os.path.dirname(f)).removeprefix("code_v1_"), [json.loads(x) for x in h]))
    return out


# main ----------------------------------------------------------------------------------------
def check(mode, languages):
    """The answer key goes through the same test as the programs of the models."""
    bad = 0
    for task in NAMES:
        for lang in languages:
            sources = {}
            for name, source in ((f"{task}.{LANGUAGES[lang][1]}",) * 2, ("plot.py", f"plot_{task}.py")):
                with open(os.path.join(TASKS, "key", source), encoding="utf-8") as f:
                    sources[name] = f.read()
            r = test(sources, os.path.join(RUNS, "check", f"{task}_{lang}"), task, lang, 1, mode)
            bad += not r["solved"]
            print(f"{NAMES[task]}, {LANGUAGES[lang][0]}: " + (f"right, {r['program_seconds']} s" if r["solved"] else "WRONG: " + "; ".join(
                f"{k}: {v}" for k, v in r["checks"].items() if v is not True)), flush=True)
    print(f"\n{bad} of {len(NAMES) * len(languages)} are wrong. Send me this output, please." if bad else "\nAll right: every language works in the sandbox, and the test knows the right answers.")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="run the right programs through the test, no model")
    ap.add_argument("--report", action="store_true", help="only the table")
    ap.add_argument("--tries", type=int, default=3, help="how often every program is written")
    ap.add_argument("--jobs", type=int, default=3, help="programs that are written at the same time")
    ap.add_argument("--context", type=int, default=60000, help="tokens that one chat may hold before it has to end")
    ap.add_argument("--languages", nargs="+", choices=list(LANGUAGES), default=list(LANGUAGES))
    ap.add_argument("--role", default="coder", help="section of config.json")
    args = ap.parse_args()
    if args.report:
        return print(report(saved_runs()))
    mode, note = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))              # nobody can read the answers
    print(f"[sandbox] {note}")
    if mode != "bwrap":
        raise SystemExit("This exam runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    if args.check:
        sys.exit(1 if check(mode, args.languages) else 0)
    from llm import load_config
    from step5_agent import code_version
    from step6_ideas import make_model
    from tools.export_runs import clean
    model = make_model(load_config(), args.role)
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers. Start one first.")
    who = re.sub(r"(-\d+-of-\d+)?\.gguf$", "", os.path.basename(str(info.get("model_path"))))
    if not (info.get("modalities") or {}).get("vision"):
        raise SystemExit(f"{who} runs without its picture file, so it cannot see its pictures. For Muse: see servers/pc/start_glimmer.sh")
    jobs = [(f"{task}_{lang}_{k}", task, lang, k) for k in range(1, args.tries + 1) for lang in args.languages for task in NAMES]
    base, version = os.path.join(RUNS, who), code_version()
    with open(os.path.join(AGENTS, "prompts", "builder_v1.md"), encoding="utf-8") as f:
        system = f.read()

    def load(name):
        path = os.path.join(base, name, "record.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def save(record):
        with open(os.path.join(base, record["name"], "record.json.new"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1, ensure_ascii=False)
        os.replace(f.name, f.name.removesuffix(".new"))

    def write(job):
        name, task, lang, k = job
        folder = os.path.join(base, name)
        fill(os.path.join(folder, "work"), task, k)
        started = time.time()
        r = build(model, system, task_text(task, lang), Workshop(os.path.join(folder, "work"), mode, timeout=LIMIT, ram_gb=2, threads=THREADS), os.path.join(folder, "transcript.md"),
                  max_context=args.context)
        record = {"name": name, "task": task, "lang": lang, "try": k, "started": round(started, 1), "date": dt.date.today().isoformat(), "max_context": args.context, **r, "sources": source_files(os.path.join(folder, "work"), task, lang),
                  "server": {k: info.get(k) for k in ("build_info", "n_ctx", "total_slots")}, "code_version": version}
        save(record)
        return record

    todo = [j for j in jobs if load(j[0]) is None]
    print(f"[model] {who}: {len(jobs)} programs, {len(jobs) - len(todo)} are there already", flush=True)
    pool = ThreadPoolExecutor(args.jobs)
    try:
        work = [pool.submit(write, j) for j in todo]
        for n, f in enumerate(as_completed(work), 1):
            r = f.result()
            print(f"[{n}/{len(todo)}] {r['name']}: {'done' if r['end'] == 'finish' else 'stopped by the ' + r['end']}, {r['seconds'] / 60:.1f} min, {r['tokens']:,} tokens, "
                  f"{r['runs']} commands ({r['failed_runs']} failed), {r['looks']} looks", flush=True)
    except (KeyboardInterrupt, RuntimeError) as e:
        sandbox.stop_all()
        print(f"\n{'Stopped.' if isinstance(e, KeyboardInterrupt) else 'The server does not answer: ' + str(e)[:300]}\nThe same line goes on with the programs that are missing.", flush=True)
        os._exit(1)                                       # the other chats do not wait for their answers
    pool.shutdown()

    print("\nNow every program runs again, one after the other.", flush=True)
    out = os.path.join(RESULTS, f"code_v1_{who}")
    rows, there = [], {j[0]: j for j in jobs}
    for d in os.listdir(base):                            # tries of an earlier run with more tries or languages stay in the table
        if d not in there and (r := load(d)):
            there[d] = (d, r["task"], r["lang"], r["try"])
    for name, task, lang, k in sorted(there.values(), key=lambda j: (j[3], list(LANGUAGES).index(j[2]), list(NAMES).index(j[1]))):
        r = load(name)
        if "test" not in r:
            r["test"] = test(r["sources"], os.path.join(base, name, "test"), task, lang, k, mode)
            save(r)
        t = r["test"]
        print(f"{name}: " + (f"solved, {t['program_seconds']} s" if t["solved"] else "; ".join(f"{a}: {b}" for a, b in t["checks"].items() if b is not True)[:300]), flush=True)
        folder = os.path.join(out, "programs", name)
        os.makedirs(folder, exist_ok=True)
        for file, text in r["sources"].items():
            with open(os.path.join(folder, file), "w", encoding="utf-8", newline="\n") as f:
                f.write(clean(text))
        try:
            small_picture(os.path.join(base, name, "test"), task, os.path.join(out, "pictures", name + ".jpg"))
        except (OSError, ValueError):
            pass                                          # the test has already said that the picture is broken
        if not t["solved"]:
            with open(os.path.join(base, name, "transcript.md"), encoding="utf-8") as f, open(os.path.join(folder, "transcript.md"), "w", encoding="utf-8", newline="\n") as g:
                g.write(clean(f.read()))
        rows.append({a: b for a, b in r.items() if a != "sources"})
    with open(os.path.join(out, "tries.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(clean(json.dumps(r, ensure_ascii=False)) + "\n" for r in rows)
    text = report(saved_runs())
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"\n{text}\nSave it: git add results && git commit -m 'Code exam: {who}' && git pull --rebase && git push")


if __name__ == "__main__":
    main()
