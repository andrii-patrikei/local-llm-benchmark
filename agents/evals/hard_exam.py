"""The hard exam: eight tasks where a program easily runs, looks good and is still wrong. What does a second look really bring?

In the code exam Muse solved 23 of 24 programs, so a reviewer had almost nothing to repair. Here are eight harder tasks, each in C++ and
in Julia, each tried twice, 32 programs:
  deepzoom     a Mandelbrot window that is 7e-50 wide. Ordinary numbers have too few digits
  buddhabrot   where do the points go before they leave? Ten million visits, and no thread may lose one
  islands      all the land that hangs together in a picture of 419 million points, with 1 GB of memory
  centres      all points of period 12. Is the list complete?
  doubling     the road into chaos of a rare map, to 25 digits
  recurrence   how a signal comes back to old places. Many definitions that are easy to mix up
  dtwsom       a map of movements with different lengths (dynamic time warping)
  hexsom       a hexagonal map without edges, and groups of nodes that touch

One model writes the programs, Muse if nothing else is said. Plain code runs every program twice in an empty folder and compares every number
with the right answer (three programs have worked it out: hard_tasks/right.py and two in hard_tasks/key/). Then a new chat of Muse checks the programs,
and later one of Qwen. Neither is told if a program is right. Plain code tests once more. So we can count: right before, right after.

  python evals/hard_exam.py --check           # first, no model: does the test accept the right programs?
  python evals/hard_exam.py                   # the model on port 8081. Muse writes and then checks, every other model only checks
  python evals/hard_exam.py --writer qwen     # Qwen writes, or checks what it has written
  python evals/hard_exam.py --report          # only the table

exam.sh hard starts Muse and then Qwen. Ctrl+C ends it, the same line goes on where it stopped. Results: results/evals/hard_v1_<writer>/

Rule fixed on Dec 24, before the first run:
- With fewer than 5 wrong programs of 32 the exam was too easy again, and it says nothing about checking.
- A check is worth its time if it turns at least a quarter of the wrong programs into right ones, minus the programs that it breaks.
- If both models do that, Muse checks, unless Qwen brings at least 3 programs more: Muse is already loaded.
- If no model does it, the pipeline goes without a check.
"""
import argparse
import csv
import datetime as dt
import functools
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, HERE]
import sandbox  # noqa: E402
from builder import Workshop, build  # noqa: E402
from code_exam import LANGUAGES as ALL_LANGUAGES  # noqa: E402
from code_exam import THREADS, busy, middle, results, table  # noqa: E402
from review_exam import FINISH  # noqa: E402

RESULTS, RUNS, TEXTS = os.path.join(AGENTS, "results", "evals"), os.path.join(AGENTS, "runs", "hard_exam"), os.path.join(HERE, "hard_tasks")
LIMIT, STEPS, TRIES = 120, 40, 2                          # seconds for one command, tool calls for one chat, how often every program is written
LANGUAGES = {lang: ALL_LANGUAGES[lang] for lang in ("cpp", "julia")}
NAMES = {"deepzoom": "Deep zoom", "buddhabrot": "Buddhabrot", "islands": "Islands", "centres": "Centres", "doubling": "Road into chaos",
         "recurrence": "Recurrence", "dtwsom": "Map of movements", "hexsom": "Hexagonal map"}
INPUTS = {"deepzoom": ["centre.txt"], "recurrence": ["signal.csv"], "dtwsom": ["recordings.csv", "start.csv", "order.csv"], "hexsom": ["states.csv", "start_nodes.csv"]}
RAM = {"islands": 1}                                      # GB, all others 2
ERROR = {"recurrence": 1e-9, "dtwsom": 1e-6, "hexsom": 1e-6}     # how far off a number may be, as a share. Whole numbers have to be right


# the test: plain code, True or a text that says what is wrong ---------------------------------
@functools.cache
def answers():
    with open(os.path.join(TEXTS, "answers.json"), encoding="utf-8") as f:
        numbers = json.load(f)
    with np.load(os.path.join(TEXTS, "answers.npz")) as f:
        return numbers, {k: f[k] for k in f.files}


def compare(r, key, error=0.0):
    """The numbers of results.json against the right ones. error: how far off they may be, as a share."""
    wrong = []
    for name, right in key.items():
        got, want = np.array(r[name], float), np.array(right, float)
        if got.shape != want.shape or not np.all(np.abs(got - want) <= error * np.abs(want)):
            wrong.append(f"{name} is {r[name]}, right is {right}")
    return not wrong or "; ".join(wrong)


def right_numbers(task):
    return lambda folder: compare(results(folder), {k: v for k, v in answers()[0][task].items() if k != "sha256"}, ERROR.get(task, 0))


def off(values, right, what, error=1e-6):
    """Two arrays of numbers. True if they are the same, up to error."""
    if values.shape != right.shape:
        return f"{what}: {values.shape} numbers, right is {right.shape}"
    d = np.abs(values - right)
    return bool(np.all(d <= error)) or f"{what}: {int((~(d <= error)).sum())} of {d.size} numbers are wrong, the largest difference is {np.nanmax(d):.3g}"


def first_wrong(*checks):
    return next((c for c in checks if c is not True), True)


def zoom_counts(folder):
    c = np.fromfile(os.path.join(folder, "counts.bin"), "<u2")
    if c.size != 160 * 240:
        return f"counts.bin has {c.size} numbers"
    wrong = float((c.reshape(160, 240) != answers()[1]["counts"]).mean())
    return wrong <= 0.001 or f"{100 * wrong:.1f} % of the counts are wrong"


def zoom_numbers(folder):
    """One count in 1000 may be wrong, so they only have to fit to the program's own counts."""
    c = np.fromfile(os.path.join(folder, "counts.bin"), "<u2").astype(int)
    return compare(results(folder), {"inside": int((c == 0).sum()), "smallest": int(c[c > 0].min()), "total": int(c.sum())})


def visits(folder):
    path = os.path.join(folder, "maps.bin")
    if os.path.getsize(path) != 3 * 400 * 400 * 4:
        return f"maps.bin has {os.path.getsize(path)} bytes"
    m = np.fromfile(path, "<u4")
    if hashlib.sha256(m.tobytes()).hexdigest() == answers()[0]["buddhabrot"]["sha256"]:
        return True
    blocks, right = m.reshape(3, 80, 5, 80, 5).sum((2, 4), dtype=np.int64), answers()[1]["blocks"].astype(np.int64)
    share = [100 * abs(blocks[i] - right[i]).sum() / right[i].sum() for i in range(3)]
    return "wrong visits, compared in blocks of 5 x 5 cells: " + ", ".join(f"map {i}: {s:.3g} %" for i, s in enumerate(share))


def island_list(folder):
    t, right = table(os.path.join(folder, "islands.csv")), answers()[1]["islands"]
    got = np.stack([t[c] for c in ("size", "left", "right", "top", "bottom")], 1)
    if got.shape != right.shape:
        return f"islands.csv has {len(got)} islands"
    bad = np.flatnonzero((got != right).any(1))
    return not bad.size or f"{bad.size} of 200 islands are wrong, the first one is number {bad[0] + 1}: {got[bad[0]].astype(int).tolist()}, right is {right[bad[0]].tolist()}"


def all_centres(folder):
    """No list of right answers is needed: z12 has 2048 different zeros, 38 of them have a smaller period. So 2010 different centres are all of them."""
    t = table(os.path.join(folder, "centres.csv"))
    c, right = t["x"] + 1j * t["y"], answers()[0]["centres"]["centres"]
    near = c.copy()
    for turn in range(2):
        z, d, early = np.zeros_like(c), np.zeros_like(c), np.full(c.shape, 9.0)
        for n in range(1, 13):
            z, d = z * z + near, 2 * z * d + 1
            if n in (1, 2, 3, 4, 6):
                early = np.minimum(early, abs(z))
        step = z / d                                      # Newton: how far the next zero is away
        if turn == 0:
            good, near = (abs(step.real) <= 1e-13) & (abs(step.imag) <= 1e-13), near - step
    good &= early > 1e-6
    order = np.sort_complex(np.round(near[good], 9))
    different = 1 + int((np.diff(order) != 0).sum()) if order.size else 0
    wrong = []
    if not good.all():
        wrong.append(f"{int((~good).sum())} numbers are not a centre of period 12, or off by more than 1e-13")
    if different < good.sum():
        wrong.append(f"{int(good.sum()) - different} are in the list twice")
    if different < right:
        wrong.append(f"{right - different} of {right} centres are missing")
    if not wrong and (t["y"] == 0).sum() != answers()[0]["centres"]["real"]:
        wrong.append(f"{int((t['y'] == 0).sum())} have y = 0")
    return not wrong or "; ".join(wrong)


def doubling_steps(folder):
    with open(os.path.join(folder, "steps.csv"), encoding="utf-8-sig") as f:
        rows = {int(r["n"]): r for r in csv.DictReader(f, skipinitialspace=True)}
    key, wrong = answers()[0]["doubling"], []
    if sorted(rows) != list(range(1, 11)):
        return f"steps.csv has the steps {sorted(rows)}"
    for n in range(1, 11):
        for name, error in (("a", Fraction(1, 10 ** 25)), ("delta", Fraction(1, 10 ** 10))):
            d = abs(Fraction(rows[n][name].strip()) - Fraction(key[name][n - 1]))
            if d > error:
                wrong.append(f"{name}({n}) is off by {float(d):.2g}")
    return not wrong or ", ".join(wrong[:6])


def doubling_limits(folder):
    r, key = results(folder), answers()[0]["doubling"]
    d, a = abs(float(r["delta"]) - key["delta_limit"]), abs(float(r["limit"]) - float(key["a_limit"]))
    return (d <= 1e-4 and a <= 1e-12) or f"the limit of delta is off by {d:.2g}, the limit of a by {a:.2g}"


def ordered(folder, name, keys, size):
    """A CSV file with its rows in the order of keys. size: how many rows it must have."""
    t = table(os.path.join(folder, name))
    order = np.lexsort([t[k] for k in reversed(keys)])
    if len(order) != size or len(np.unique(np.stack([t[k] for k in keys], 1), axis=0)) != size:
        raise ValueError(f"{name} does not have {size} different rows")
    return {k: v[order] for k, v in t.items()}


def movement_weights(folder):
    t = ordered(folder, "weights.csv", ["node", "step"], 960)
    return off(np.stack([t["a"], t["b"]], 1).reshape(20, 48, 2), answers()[1]["dtw_weights"], "weights.csv")


def movement_nodes(folder):
    t, key = ordered(folder, "nodes.csv", ["recording"], 90), answers()[1]
    return first_wrong(off(t["node"], key["dtw_nodes"], "best nodes", 0), off(t["distance"], key["dtw_distances"], "distances"))


def hex_nodes(folder):
    t, key = ordered(folder, "nodes.csv", ["node"], 120), answers()[1]
    return first_wrong(off(np.stack([t[f"w{i}"] for i in range(1, 6)], 1), key["hex_weights"], "weights"), off(t["u"], key["hex_u"], "u"))


def hex_groups(folder):
    return off(ordered(folder, "nodes.csv", ["node"], 120)["group"], answers()[1]["hex_groups"], "group", 0)


def hex_rows(folder):
    return off(ordered(folder, "rows.csv", ["row"], 1500)["node"], answers()[1]["hex_nodes"], "rows.csv", 0)


TESTS = {"deepzoom": [("counts", zoom_counts), ("numbers", zoom_numbers)],
         "buddhabrot": [("maps", visits), ("numbers", right_numbers("buddhabrot"))],
         "islands": [("list", island_list), ("numbers", right_numbers("islands"))],
         "centres": [("list", all_centres), ("numbers", right_numbers("centres"))],
         "doubling": [("steps", doubling_steps), ("limits", doubling_limits)],
         "recurrence": [("numbers", right_numbers("recurrence"))],
         "dtwsom": [("weights", movement_weights), ("nodes", movement_nodes), ("numbers", right_numbers("dtwsom"))],
         "hexsom": [("weights", hex_nodes), ("rows", hex_rows), ("groups", hex_groups), ("numbers", right_numbers("hexsom"))]}


NUMBERS = {task: [k for k in key if k != "sha256"] for task, key in answers()[0].items()} | {"doubling": ["delta", "limit"]}       # the names in results.json


# one program ---------------------------------------------------------------------------------
def file_name(task, lang):
    return f"{task}.{LANGUAGES[lang][1]}"


def commands(task, lang):
    return [(n, c.format(task)) for n, c in (("compile", LANGUAGES[lang][2]), ("program", LANGUAGES[lang][3])) if c]


def fill(folder, task, text=None, lang=None):
    """A folder with the input files, and with the program if there is one."""
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    for name in INPUTS.get(task, []):
        shutil.copy(os.path.join(TEXTS, "input", name), folder)
    if text is not None:
        with open(os.path.join(folder, file_name(task, lang)), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)


def task_text(task, lang):
    language, _, _, _, note = LANGUAGES[lang]
    text = ""
    for name in (task, "ending"):
        with open(os.path.join(TEXTS, name + ".md"), encoding="utf-8") as f:
            text += f.read()
    inputs = " with a fresh copy of the input files" if INPUTS.get(task) else ""
    for name, value in (("language", language), ("file", file_name(task, lang)), ("note", note), ("threads", THREADS), ("limit", LIMIT), ("ram_gb", RAM.get(task, 2)), ("inputs", inputs),
                        ("commands", "\n".join("  " + c for _, c in commands(task, lang)))):
        text = text.replace("{" + name + "}", str(value))
    return text


def source(folder, task, lang):
    """The program that counts, or "". A link that a program has made does not count."""
    path = os.path.join(folder, file_name(task, lang))
    if not os.path.isfile(path) or os.path.islink(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def test(text, folder, task, lang, mode):
    """Runs a program in an empty folder and checks what comes out. If everything is right it runs a second time: threads that disturb each
    other do not go wrong every time."""
    fill(folder, task, text, lang)
    out = {"checks": {"runs": True}, "program_seconds": None, "peak_mb": None, "warnings": 0, "numbers": None}
    shop, checks = Workshop(folder, mode, timeout=LIMIT, ram_gb=RAM.get(task, 2), threads=THREADS), out["checks"]
    cores = f"taskset -c 0-{min(THREADS, os.cpu_count() or 1) - 1} "             # a program that starts more threads gets no more of the processor

    def go(step, command):
        rc, _, err, info = shop.command((cores if step == "program" else "") + command, niceness=0)
        if step == "compile":
            out["warnings"] = err.count("warning:")
        elif out["program_seconds"] is None:
            out["program_seconds"], out["peak_mb"] = info["seconds"], info["peak_mb"]
        if rc != 0:
            checks["runs"] = f"{command}: {'exit code ' + str(rc) if rc is not None else 'stopped'}. {err.replace(folder + os.sep, '').strip()[-300:]}"
        return rc == 0
    if not text:
        checks["runs"] = f"there is no {file_name(task, lang)}"
    elif all(go(step, c) for step, c in commands(task, lang)[:-1]):
        before = set(os.listdir(folder))
        for turn in ("", ", second run"):
            for name in set(os.listdir(folder)) - before:
                path = os.path.join(folder, name)
                shutil.rmtree(path) if os.path.isdir(path) and not os.path.islink(path) else os.remove(path)
            if go(*commands(task, lang)[-1]):
                for name, check in TESTS[task]:
                    try:
                        good = check(folder)
                    except Exception as e:                # a file is missing or cannot be read
                        good = f"{type(e).__name__}: {str(e)[:200]}".replace(folder + os.sep, "")
                    checks[name] = True if good is True else good + turn
            if not all(v is True for v in checks.values()):
                break
    try:
        r = results(folder)
        out["numbers"] = {k: r[k] for k in NUMBERS[task]}  # to see if two programs agree
    except (OSError, ValueError, KeyError, TypeError):
        pass
    out["solved"] = len(checks) > 1 and all(v is True for v in checks.values())
    return out


def said_wrong(t):
    return "; ".join(f"{k}: {v}" for k, v in t["checks"].items() if v is not True).replace("\n", " ")


# the table -----------------------------------------------------------------------------------
def agree(task, a, b):
    """Do two programs have the same numbers in results.json, as far as the task asks for it?"""
    if not a or not b:                                    # one of them has no numbers
        return False
    try:
        if task == "doubling":
            return abs(float(a["delta"]) - float(b["delta"])) <= 2e-4 and abs(float(a["limit"]) - float(b["limit"])) <= 2e-12
        return compare(a, b, {**ERROR, "deepzoom": 1e-4}.get(task, 0)) is True
    except (KeyError, TypeError, ValueError):             # or something else in their place
        return False


def vote(rows):
    """No model at all: plain code compares all programs of a task and takes the result that most of them have. None if no two agree."""
    sets = []
    for r in rows:
        same = next((s for s in sets if agree(r["task"], s[0]["test"]["numbers"], r["test"]["numbers"])), None)
        same.append(r) if same else sets.append([r])
    sets.sort(key=len, reverse=True)
    if not sets or len(sets[0]) < 2 or (len(sets) > 1 and len(sets[1]) == len(sets[0])):
        return None
    return any(r["test"]["solved"] for r in sets[0])


def report(writer, rows, reviews):
    """rows: the programs. reviews: {model: its checks}."""
    files = f"Model files: {', '.join(dict.fromkeys([writer, *reviews]))}. The build of the engine is in tries.jsonl and reviews.jsonl."
    if len({name.split("-")[0] for name in reviews}) == len(reviews):           # the first word is enough
        writer, reviews = writer.split("-")[0], {name.split("-")[0]: R for name, R in reviews.items()}
    after = {who: {r["name"]: r["after"]["solved"] for r in R} for who, R in reviews.items()}
    columns = [("Right before", {r["name"]: r["test"]["solved"] for r in rows})] + [(f"after {who} has checked", a) for who, a in after.items()]

    def line(name, choose=lambda r: True, bold=""):
        R = [r for r in rows if choose(r)]
        return f"| {name} | " + " | ".join(f"{bold}{sum(a[r['name']] for r in R if r['name'] in a)} of {sum(r['name'] in a for r in R)}{bold}" for _, a in columns) + " |"
    right = columns[0][1]
    L = ["# The hard exam: what does a second look really bring?", "", f"Eight hard tasks in C++ and Julia, written by {writer}, checked by plain code. How it works: [hard_exam.py](../../../evals/hard_exam.py)", "", files, "",
         "| | " + " | ".join(name for name, _ in columns) + " |", "|---|" + "---|" * len(columns), line("**Right programs**", bold="**")]
    L += [line(name, lambda r: r["lang"] == lang) for lang, (name, *_) in LANGUAGES.items()] + [line(name, lambda r: r["task"] == task) for task, name in NAMES.items()]
    wrong, gain = [n for n, ok in right.items() if not ok], {}
    if reviews:
        L += ["", "| The checks | " + " | ".join(reviews) + " |", "|---|" + "---|" * len(reviews)]
        for who, R in reviews.items():
            repaired, broken = sum(not right[r["name"]] and r["after"]["solved"] for r in R), sum(right[r["name"]] and not r["after"]["solved"] for r in R)
            gain[who] = (repaired, broken, len(R))

        def both(name, f):
            return f"| {name} | " + " | ".join(str(f(R)) for R in reviews.values()) + " |"

        def count(good, choose):
            return lambda R: f"{sum(good(r) for r in R if choose(r))} of {sum(choose(r) for r in R)}"
        was_wrong, was_right, blamed = (lambda r: not right[r["name"]]), (lambda r: right[r["name"]]), (lambda r: r["verdict"] == "wrong")
        L += [both("**Wrong programs repaired**", count(lambda r: r["after"]["solved"], was_wrong)), both("Wrong programs called wrong", count(blamed, was_wrong)),
              both("**Right programs broken**", count(lambda r: not r["after"]["solved"], was_right)), both("Right programs called wrong", count(blamed, was_right)),
              both("Minutes for one check (middle of all)", lambda R: middle([r["seconds"] / 60 for r in R], "{:.1f}")), both("Minutes for all, several at the same time", lambda R: f"{busy(R):.0f}"),
              both("Tokens for one check (middle of all)", lambda R: middle([r["tokens"] for r in R])), both("Stopped by the limit of tool calls or tokens", lambda R: sum(r["end"] != "finish" for r in R))]
    votes = {task: vote([r for r in rows if r["task"] == task]) for task in NAMES if sum(r["task"] == task for r in rows) > 1}
    L += ["", f"{writer} needed {middle([r['seconds'] / 60 for r in rows], '{:.1f}')} minutes and {middle([r['tokens'] for r in rows])} tokens for one program (middle of all), {busy(rows):.0f} minutes for all of them. "
          f"{sum(r['end'] != 'finish' for r in rows)} were stopped by the limit of tool calls or tokens."]
    if votes:
        L += ["", "Without any check: if plain code only compares the programs of a task and takes the result that most of them have, it gets the right one in "
              f"{sum(v is True for v in votes.values())} of {len(votes)} tasks, a wrong one in {sum(v is False for v in votes.values())}, and none in {sum(v is None for v in votes.values())}."]
    L += ["", "What was wrong, and who has repaired it:", ""]
    for r in rows:
        broken = [who for who, a in after.items() if right[r["name"]] and a.get(r["name"]) is False]
        if not right[r["name"]]:
            helped = ", ".join(f"{who}: {'repaired' if a[r['name']] else 'still wrong'}" for who, a in after.items() if r["name"] in a)
            L.append(f"- {r['name']}: {said_wrong(r['test'])[:400]}" + (f" **{helped}**" if helped else ""))
        L += [f"- {r['name']} was right, **{who} broke it**: {said_wrong(next(x for x in reviews[who] if x['name'] == r['name'])['after'])[:300]}" for who in broken]
    if L[-1] == "":
        L.append("- nothing")
    L += ["", "Rule fixed before the first run: with fewer than 5 wrong programs of 32 the exam was too easy. A check is worth its time if it turns at least a quarter of the wrong programs into right ones, "
          "minus the programs that it breaks. If both models do that, Muse checks, unless Qwen brings at least 3 programs more. If no model does it, the pipeline goes without a check."]
    if len(rows) == TRIES * len(NAMES) * len(LANGUAGES):
        if len(wrong) < 5:
            L += ["", f"**Only {len(wrong)} of {len(rows)} programs were wrong: too easy to say anything about checking.**"]
        elif gain:
            worth = {}
            for who, (repaired, broken, n) in gain.items():
                good = n == len(rows) and repaired - broken >= len(wrong) / 4
                L += ["", f"**{who} repaired {repaired} of {len(wrong)} and broke {broken}: {'not finished' if n < len(rows) else 'worth its time' if good else 'not worth its time'}.**"]
                if good:
                    worth[who.lower()[:4]] = repaired - broken
            if all(n == len(rows) for _, _, n in gain.values()) and {"muse", "qwen"} <= {w.lower()[:4] for w in gain}:
                best = "no" if not worth else "Qwen" if "muse" not in worth or worth.get("qwen", 0) >= worth["muse"] + 3 else "Muse"
                L += ["", "**The pipeline goes without a check.**" if best == "no" else f"**{best} checks.**"]
    return "\n".join(L) + "\n"


def saved(writer):
    """(folder, name of the model, its programs, {model: its checks}) of a writer, from results/. None if there is nothing."""
    folders = [f for f in sorted(glob.glob(os.path.join(RESULTS, "hard_v1_*"))) if os.path.basename(f).lower().startswith("hard_v1_" + writer.lower()) and os.path.exists(os.path.join(f, "tries.jsonl"))]
    if not folders:
        return None

    def read(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(x) for x in f]
    reviews = {os.path.basename(os.path.dirname(f)).removeprefix("checked_by_"): read(f) for f in sorted(glob.glob(os.path.join(folders[0], "checked_by_*", "reviews.jsonl")))}
    return folders[0], os.path.basename(folders[0]).removeprefix("hard_v1_"), read(os.path.join(folders[0], "tries.jsonl")), reviews


def write_report(writer):
    folder, name, rows, reviews = saved(writer)
    text = report(name, rows, reviews)
    if os.path.exists(os.path.join(folder, "gallery.jpg")):
        text += "\nOne picture for every task, drawn by plain code from the first right program:\n\n![Eight pictures](gallery.jpg)\n"
    with open(os.path.join(folder, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return text


# main ----------------------------------------------------------------------------------------
def check(mode, jobs):
    """The answer key goes through the same test as the programs of the models."""
    bad = 0
    for _, task, lang, _ in jobs:
        t = test(source(os.path.join(TEXTS, "key"), task, lang), os.path.join(RUNS, "check", f"{task}_{lang}"), task, lang, mode)
        bad += not t["solved"]
        print(f"{NAMES[task]}, {LANGUAGES[lang][0]}: " + (f"right, {t['program_seconds']} s, {t['peak_mb']:.0f} MB" if t["solved"] else f"WRONG: {said_wrong(t)}"), flush=True)
    print(f"\n{bad} of {len(jobs)} are wrong. Send me this output, please." if bad else "\nAll right: both languages work in the sandbox, and the test knows the right answers.")
    return bad


def read_record(folder):
    path = os.path.join(folder, "record.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_record(folder, record):
    path = os.path.join(folder, "record.json")
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1, ensure_ascii=False)
    os.replace(path + ".new", path)


def hash_of(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def in_parallel(work, todo, jobs, say):
    """work(item) for every item, several at the same time. Ctrl+C or a server that is gone ends everything, what is done stays."""
    pool = ThreadPoolExecutor(jobs)
    try:
        for n, f in enumerate(as_completed([pool.submit(work, item) for item in todo]), 1):
            r = f.result()
            print(f"[{n}/{len(todo)}] {r['name']}: {say(r)}, {r['seconds'] / 60:.1f} min, {r['tokens']:,} tokens, {r['steps']} tool calls"
                  + ("" if r["end"] == "finish" else f", stopped by the {r['end']}"), flush=True)
    except (KeyboardInterrupt, RuntimeError) as e:
        sandbox.stop_all()
        print(f"\n{'Stopped.' if isinstance(e, KeyboardInterrupt) else 'The server does not answer: ' + str(e)[:300]}\nThe same line goes on with what is missing.", flush=True)
        os._exit(1)                                       # the other chats do not wait for their answers
    pool.shutdown()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="run the right programs through the test, no model")
    ap.add_argument("--report", action="store_true", help="only the table")
    ap.add_argument("--writer", default="muse", help="whose programs: the model that writes them. Every other model only checks them")
    ap.add_argument("--tries", type=int, default=TRIES, help="how often every program is written")
    ap.add_argument("--jobs", type=int, default=3, help="programs or checks at the same time")
    ap.add_argument("--context", type=int, default=60000, help="tokens that one chat may hold before it has to end")
    ap.add_argument("--tasks", nargs="+", choices=list(NAMES), default=list(NAMES))
    ap.add_argument("--languages", nargs="+", choices=list(LANGUAGES), default=list(LANGUAGES))
    ap.add_argument("--role", default="coder", help="section of config.json")
    args = ap.parse_args()
    if args.report:
        return print(write_report(args.writer) if saved(args.writer) else f"There are no programs of {args.writer} yet.")
    mode, note = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))              # nobody can read the answers
    print(f"[sandbox] {note}")
    if mode != "bwrap":
        raise SystemExit("This exam runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    if args.check:
        sys.exit(1 if check(mode, [("", task, lang, 0) for lang in args.languages for task in args.tasks]) else 0)
    from llm import load_config
    from step5_agent import code_version
    from step6_ideas import make_model
    from tools.export_runs import clean
    model = make_model(load_config(), args.role)
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers. Start one first.")
    who, eyes = re.sub(r"(-\d+-of-\d+)?\.gguf$", "", os.path.basename(str(info.get("model_path")))), bool((info.get("modalities") or {}).get("vision"))
    about = {"max_context": args.context, "server": {k: info.get(k) for k in ("build_info", "n_ctx", "total_slots")}, "code_version": code_version()}

    def prompt(name):
        with open(os.path.join(AGENTS, "prompts", name), encoding="utf-8") as f:
            return f.read()

    def workshop(folder, task, **more):
        return Workshop(folder, mode, timeout=LIMIT, ram_gb=RAM.get(task, 2), threads=THREADS, eyes=eyes, **more)

    def keep(folder, r, lang, task, text, transcript):
        """The program, and what the model did if that is worth reading."""
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, file_name(task, lang)), "w", encoding="utf-8", newline="\n") as f:
            f.write(clean(text))
        if transcript:
            with open(os.path.join(r, "transcript.md"), encoding="utf-8") as f, open(os.path.join(folder, "transcript.md"), "w", encoding="utf-8", newline="\n") as g:
                g.write(clean(f.read()))

    # the programs
    if who.lower().startswith(args.writer.lower()):
        base, out, system = os.path.join(RUNS, who), os.path.join(RESULTS, f"hard_v1_{who}"), prompt("builder_v1.md")
        jobs = [(f"{task}_{lang}_{k}", task, lang, k) for k in range(1, args.tries + 1) for lang in args.languages for task in args.tasks]

        def write(job):
            name, task, lang, k = job
            folder, started = os.path.join(base, name), time.time()
            fill(os.path.join(folder, "work"), task)
            r = build(model, system, task_text(task, lang), workshop(os.path.join(folder, "work"), task), os.path.join(folder, "transcript.md"), max_steps=STEPS, max_context=args.context)
            record = {"name": name, "task": task, "lang": lang, "try": k, "started": round(started, 1), "date": dt.date.today().isoformat(), **about, **r, "source": source(os.path.join(folder, "work"), task, lang)}
            save_record(folder, record)
            return record
        todo = [j for j in jobs if read_record(os.path.join(base, j[0])) is None]
        print(f"[model] {who} writes {len(jobs)} programs, {len(jobs) - len(todo)} are there already", flush=True)
        in_parallel(write, todo, args.jobs, lambda r: "written")
        print("\nNow plain code runs every program twice, one after the other.", flush=True)
        there = [r for d in sorted(os.listdir(base)) if (r := read_record(os.path.join(base, d)))]          # also the tries of an earlier run
        there.sort(key=lambda r: (r["try"], list(LANGUAGES).index(r["lang"]), list(NAMES).index(r["task"])))
        for r in there:
            folder = os.path.join(base, r["name"])
            if "test" not in r:
                r["test"] = test(r["source"], os.path.join(folder, "test"), r["task"], r["lang"], mode)
                save_record(folder, r)
            print(f"{r['name']}: " + (f"right, {r['test']['program_seconds']} s" if r["test"]["solved"] else said_wrong(r["test"])[:300]), flush=True)
            keep(os.path.join(out, "programs", r["name"]), folder, r["lang"], r["task"], r["source"], not r["test"]["solved"])
        with open(os.path.join(out, "tries.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            f.writelines(clean(json.dumps({a: b for a, b in r.items() if a != "source"}, ensure_ascii=False)) + "\n" for r in there)
        try:
            from hard_tasks.draw import gallery
            gallery({r["task"]: os.path.join(base, r["name"], "test") for r in reversed(there) if r["test"]["solved"]}, os.path.join(out, "gallery.jpg"))
        except Exception as e:                            # a picture is no reason to stop
            print(f"No picture: {type(e).__name__}: {str(e)[:200]}")

    # the checks
    known = saved(args.writer)
    if known is None:
        raise SystemExit(f"There are no programs of {args.writer} yet. Start that model and this line first.")
    out, writer, rows, _ = known
    rows = [r for r in rows if r["task"] in args.tasks and r["lang"] in args.languages and r["try"] <= args.tries]
    base, system = os.path.join(RUNS, writer, f"checked_by_{who}"), prompt("code_reviewer_v2.md")
    texts = {r["name"]: source(os.path.join(out, "programs", r["name"]), r["task"], r["lang"]) for r in rows}

    def done(r):
        old = read_record(os.path.join(base, r["name"]))
        return old if old and old["checked"] == hash_of(texts[r["name"]]) else None

    def review(r):
        name, task, lang, text = r["name"], r["task"], r["lang"], texts[r["name"]]
        folder, started, file = os.path.join(base, name), time.time(), file_name(task, lang)
        fill(os.path.join(folder, "work"), task, text or None, lang)
        handed_in = f"## {file}\n\n````\n{text.rstrip()}\n````" if text else f"The file {file} is missing."
        got = build(model, system, f"# The task that he got\n\n{task_text(task, lang)}\n\n# The file that he has handed in\n\n{handed_in}", workshop(os.path.join(folder, "work"), task, finish=FINISH),
                    os.path.join(folder, "transcript.md"), max_steps=STEPS, max_context=args.context)
        words = str(got["said"].get("verdict", "")).lower()
        after = source(os.path.join(folder, "work"), task, lang)
        record = {"name": name, "task": task, "lang": lang, "try": r["try"], "started": round(started, 1), "date": dt.date.today().isoformat(), **about, **got, "checked": hash_of(text),
                  "verdict": "wrong" if "wrong" in words else "right" if "right" in words else "none", "changed": after != text, "source": after}
        save_record(folder, record)
        return record
    todo = [r for r in rows if done(r) is None]
    print(f"\n[model] {who} checks {len(rows)} programs of {writer}, {len(rows) - len(todo)} are done already", flush=True)
    in_parallel(review, todo, args.jobs, lambda r: f"says {r['verdict']}")
    print("\nNow plain code tests what has changed, one after the other.", flush=True)
    place, checks = os.path.join(out, f"checked_by_{who}"), []
    for r in rows:
        c, folder = done(r), os.path.join(base, r["name"])
        if "after" not in c:
            c["after"] = test(c["source"], os.path.join(folder, "test"), r["task"], r["lang"], mode) if c["changed"] else r["test"]
            save_record(folder, c)
        was, now = r["test"]["solved"], c["after"]["solved"]
        print(f"{r['name']}: was {'right' if was else 'wrong'}, said {c['verdict']}, now {'right' if now else 'wrong'}", flush=True)
        if c["changed"] or not now or c["verdict"] != ("right" if was else "wrong"):
            keep(os.path.join(place, r["name"]), folder, r["lang"], r["task"], c["source"], True)
        checks.append({a: b for a, b in c.items() if a != "source"})
    os.makedirs(place, exist_ok=True)
    with open(os.path.join(place, "reviews.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(clean(json.dumps(c, ensure_ascii=False)) + "\n" for c in checks)
    print(f"\n{write_report(args.writer)}\nSave it: git add results && git commit -m 'Hard exam: {who}' && git pull --rebase && git push")


if __name__ == "__main__":
    main()
