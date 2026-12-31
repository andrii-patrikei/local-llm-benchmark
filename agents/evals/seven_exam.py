"""Seven very hard tasks: one coder, two reviewers. How far does brute force with everything we have get, and does Nano add something?

  centres      all 16,365 centres of period 15 of the Mandelbrot set
  orbits       all periodic orbits of the Henon map up to period 16
  sponge       clusters that wind around a closed sponge of 48 million cells, also around two directions at once
  discs        area, border and the tiniest holes of 6000 overlapping discs
  recurrence   the recurrence plot of a signal with 120,000 values (14 billion points)
  ship         a zoom into the Burning Ship, 2e-31 wide
  energies     40 energy levels of a quantum particle in the potential x^2 y^2 / 2

  1. write        Muse on xhigh writes every task 3 times in C++, three chats at once
  2. review       a new chat of Muse on xhigh checks each program and repairs it if it is wrong
  3. review       Nano on max checks the same programs from step 1. Nobody is told what is right, or what the other one has said
Then plain code tests all versions.

  bash seven.sh check                     # first, no model: does the test accept right programs on this PC?
  bash seven.sh                           # everything
  bash seven.sh ship energies             # only these tasks, all three steps
  bash seven.sh report                    # only the tables

120 tool calls and 120,000 tokens for one chat. Results: results/evals/seven_v1/
The answers were worked out by Claude in two different ways each (seven_tasks/key/). Only for centres the second check is the theory: the number of all
centres, the number of real ones, and that all are different.

Rules, fixed on Dec 29 before the first run:
- With fewer than 4 wrong programs after step 1 the tasks are too easy to say anything about the reviewers.
- Nano is worth its place if (repaired minus broken) of Nano is at least 2 higher than that of Muse. If it is 2 lower, Muse alone is better. In between: no difference shown.
- Result (Dec 30): Muse wrote 16 of 21. After Muse 17, after Nano 19, nothing broken. Repaired minus broken 1 and 3: by the rule Nano is worth its place.
- Also counted: which wrong programs only one of the two repairs, and how many tasks the majority of all versions gets right with and without Nano.
"""
import argparse
import collections
import datetime as dt
import glob
import json
import math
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
sys.path[:0] = [AGENTS, HERE]
import sandbox  # noqa: E402
from builder import Workshop, build  # noqa: E402
from hard_exam import hash_of, read_record, save_record  # noqa: E402
from review_exam import FINISH  # noqa: E402

PLACE = os.path.join(HERE, "seven_tasks")
BIG = os.environ.get("BIG", "")                              # "muse" or "nano": the test with much more room, its own folders (room.sh)
RUNS = os.path.join(AGENTS, "runs", "seven_exam" + (f"_max_{BIG}" if BIG else ""))
OUT = os.path.join(AGENTS, "results", "evals", "seven_v1" + (f"_max_{BIG}" if BIG else ""))
TRIES, STEPS, CONTEXT, LIMIT = 1 if BIG else 3, 1000 if BIG else 120, 320000 if BIG else 120000, 300
# what is not named here has to be exactly right: (allowed relative error, allowed absolute error)
ERROR = {("centres", "closest"): (1e-6, 0), ("centres", "sum_abs"): (1e-10, 0), ("orbits", "strongest"): (1e-6, 0), ("orbits", "weakest"): (1e-6, 0), ("orbits", "leftmost"): (0, 1e-9),
         ("discs", "area"): (1e-9, 0), ("discs", "border"): (1e-9, 0), ("discs", "smallest_hole"): (1e-4, 0), ("recurrence", "entropy"): (0, 1e-9), ("ship", "inside"): (0.01, 0), ("energies", "levels"): (0, 1e-5)}


def read(name):
    with open(os.path.join(PLACE, name), encoding="utf-8") as f:
        return f.read()


KEY = json.loads(read("answers.json"))


def tasks():
    out = {}
    for part in re.split(r"^# ", read("tasks.md"), flags=re.M)[1:]:
        head, body = part.split("\n", 1)
        name = head.split(" | ")[0]
        out[name] = body.strip() + "\n" + read("rules.md").replace("{task}", name)
    return out


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def compare(task, got):
    """What is wrong with the numbers of results.json, as {name: text}"""
    bad = {}
    for name, right in KEY[task].items():
        rel, ab = ERROR.get((task, name), (0, 0))
        v = got.get(name) if isinstance(got, dict) else None
        a, b = (v, right) if isinstance(right, list) else ([v], [right])
        if not isinstance(a, list) or len(a) != len(b) or not all(map(number, a)):
            bad[name] = "missing or not complete"
            continue
        off = [k for k, (x, y) in enumerate(zip(a, b)) if abs(x - y) > max(rel * abs(y) * (1 + 1e-6), ab)]
        if off:
            bad[name] = f"{a[off[0]]}, right is {b[off[0]]}" + (f" (number {off[0] + 1} of the list, {len(off)} are wrong)" if isinstance(right, list) else "")
    return bad


def ship_points(path):
    """Share of the certain points that are right, or None"""
    with np.load(os.path.join(PLACE, "ship.npz")) as f:
        right, sure = f["counts"].ravel(), np.unpackbits(f["sure"])[:f["counts"].size].astype(bool)
    if not os.path.isfile(path) or os.path.islink(path) or os.path.getsize(path) != 2 * right.size:
        return None
    return float((np.fromfile(path, "<u2") == right)[sure].mean())


def test(text, folder, task, mode, commands=None):
    """Runs a program in an empty folder. {"solved", "wrong": {name: text}, "seconds", "numbers": short text of its results}"""
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    out = {"solved": False, "wrong": {}, "seconds": None, "numbers": None}
    if not text:
        out["wrong"]["program"] = "there is no " + task + ".cpp"
        return out
    with open(os.path.join(folder, task + ".cpp"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    shop = Workshop(folder, mode, timeout=LIMIT, ram_gb=2, threads=4)
    cores = f"taskset -c 0-{min(4, os.cpu_count() or 1) - 1} "
    for command in commands or (f"g++ -O3 -march=native -std=c++17 -pthread {task}.cpp -o {task}", f"{cores}./{task}"):
        rc, _, err, info = shop.command(command, niceness=0)
        if rc != 0:
            out["wrong"]["program"] = (err.strip()[-200:] or f"exit code {rc}").replace(folder + os.sep, "")
            return out
        out["seconds"] = info["seconds"]
    try:
        path = os.path.join(folder, "results.json")
        if os.path.islink(path):
            raise ValueError("a link")
        with open(path, encoding="utf-8") as f:
            got = json.load(f)
    except (OSError, ValueError) as e:
        out["wrong"]["results.json"] = type(e).__name__
        return out
    out["wrong"] = compare(task, got)
    extra = ""
    if task == "ship":
        path = os.path.join(folder, "counts.bin")
        share = ship_points(path)
        if share is None:
            out["wrong"]["counts.bin"] = "missing or not the right size"
        else:
            extra = f" points {share:.2f}"
            if share < 0.99:
                out["wrong"]["counts.bin"] = f"{100 * share:.1f}% of the certain points are right, 99% are needed"

    def rounded(v):
        return [rounded(x) for x in v] if isinstance(v, list) else float(f"{v:.6g}") if isinstance(v, float) else v
    out["solved"] = not out["wrong"]
    out["numbers"] = "right" if out["solved"] else (json.dumps({k: rounded(got.get(k)) for k in KEY[task]} if isinstance(got, dict) else str(got)[:200], sort_keys=True) + extra)[:2000]
    return out


def said(t):
    return "; ".join(f"{k}: {v}" for k, v in t["wrong"].items()).replace("\n", " ").replace("|", "/")


# the tables ----------------------------------------------------------------------------------
def records(stage):
    """{model: {task_try: record}} of write or review"""
    out = {}
    for path in sorted(glob.glob(os.path.join(RUNS, stage, "*", "*", "record.json"))):
        r = read_record(os.path.dirname(path))
        out.setdefault(r["who"], {})[r["name"]] = r
    return out


def major(versions):
    """The result that most versions have, "" if two are equally frequent or nothing agrees"""
    n = collections.Counter(v for v in versions if v).most_common(2)
    return n[0][0] if n and n[0][1] >= 2 and (len(n) == 1 or n[0][1] > n[1][1]) else ""


def report():
    W = {n: r for X in records("write").values() for n, r in X.items()}
    if not W:
        return "Nothing is there yet.\n"
    V = {w: {n: r for n, r in X.items() if n in W and r["checked"] == hash_of(W[n]["source"])} for w, X in records("review").items()}
    who = sorted(V, key=lambda w: not w.startswith("Muse"))
    names = [w.replace("_", " ") for w in who]
    order = [f"{t}_{k}" for t in KEY for k in range(1, TRIES + 1) if f"{t}_{k}" in W]
    wrong = [n for n in order if not W[n]["test"]["solved"]]
    L = ["# Seven very hard tasks: one coder, two reviewers", "", "How it works and the rules: [seven_exam.py](../../../evals/seven_exam.py)", "",
         f"| Task | Written by {'Nano' if BIG == 'nano' else 'Muse'} | " + " | ".join("After " + n for n in names) + " |", "|---|---|" + "---|" * len(who)]

    def share(rows, field):
        return f"{sum(r[field]['solved'] for r in rows)} of {len(rows)}" if rows else "-"
    for t in [*KEY, None]:
        mine = [n for n in order if t is None or W[n]["task"] == t]
        if mine:
            L.append(f"| {t or '**All**'} | {share([W[n] for n in mine], 'test')} | " + " | ".join(share([V[w][n] for n in mine if n in V[w]], "after") for w in who) + " |")
    time_of = {"write": list(W.values()), **{w: list(V[w].values()) for w in who}}
    L += ["| Minutes for one chat (middle) | " + " | ".join(f"{statistics.median(r['seconds'] / 60 for r in X):.0f}" if X else "-" for X in time_of.values()) + " |",
          "| Tokens for one chat (middle) | " + " | ".join(f"{statistics.median(r['tokens'] for r in X):,.0f}" if X else "-" for X in time_of.values()) + " |"]
    if wrong:
        L += ["", "The wrong programs, and who has repaired them:", "", "| Program | What is wrong | It said it is finished | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(who)]
        for n in wrong:
            cells = [("**repaired**" if V[w][n]["after"]["solved"] else "seen, not repaired" if V[w][n]["verdict"] == "wrong" else "missed") if n in V[w] else "-" for w in who]
            L.append(f"| {n} | {said(W[n]['test'])[:160]} | {'yes' if W[n]['end'] == 'finish' else 'no, ' + W[n]['end']} | " + " | ".join(cells) + " |")
    net, L2 = {}, []
    for w, name in zip(who, names):
        fixed = [n for n in wrong if n in V[w] and V[w][n]["after"]["solved"]]
        broken = [n for n in order if n not in wrong and n in V[w] and not V[w][n]["after"]["solved"]]
        alarm = [n for n in order if n not in wrong and n in V[w] and V[w][n]["verdict"] == "wrong" and n not in broken]
        net[w] = len(fixed) - len(broken) if len(V[w]) == len(W) else None
        L2.append(f"- {name}: {len(fixed)} of {sum(n in V[w] for n in wrong)} wrong programs repaired, {len(broken)} right ones broken" + (f" ({', '.join(broken)})" if broken else "") + f", {len(alarm)} called wrong although right")
    L += ["", *L2]
    muse, nano = (next((w for w in who if w.startswith(x)), None) for x in ("Muse", "Nano"))
    if muse and nano:
        both = [n for n in wrong if n in V[muse] and n in V[nano]]
        only = {a: [n for n in both if V[a][n]["after"]["solved"] and not V[b][n]["after"]["solved"]] for a, b in ((muse, nano), (nano, muse))}
        L += [f"- Only {a.split('_')[0]} repairs: {', '.join(x) or 'none'}" for a, x in only.items()]
    L += ["", "What the majority of all versions says, compared by plain code:", "", "| | Tasks right | Tasks wrong | No majority |", "|---|---|---|---|"]
    groups = [("Only the 3 programs", [])] + ([("With the checks of Muse", [muse])] if muse else []) + ([("With the checks of Muse and Nano", [muse, nano])] if muse and nano else [])
    for name, use in groups:
        m = [major([W[n]["test"]["numbers"] for n in order if W[n]["task"] == t] + [V[w][n]["after"]["numbers"] for w in use for n in order if W[n]["task"] == t and n in V[w]]) for t in KEY if any(W[n]["task"] == t for n in order)]
        L.append(f"| {name} | {sum(x == 'right' for x in m)} | {sum(x not in ('', 'right') for x in m)} | {sum(x == '' for x in m)} |")
    L.append("")
    if BIG:
        L.append("One chat at a time with 320,000 tokens and 1,000 tool calls, nobody checks. The first run on Dec 30 had 3 tries with 200,000 tokens and 300 calls, see room.sh.")
    elif len(W) < TRIES * len(KEY) or not muse or not nano or net[muse] is None or net[nano] is None:
        L.append("Not finished, so no verdict yet.")
    elif len(wrong) < 4:
        L.append(f"**Only {len(wrong)} of {len(W)} programs were wrong: too easy to say anything about the reviewers.**")
    else:
        d = net[nano] - net[muse]
        L.append(f"**Repaired minus broken: Muse {net[muse]}, Nano {net[nano]}. " + ("Nano is worth its place.**" if d >= 2 else "Muse alone is better.**" if d <= -2 else "No difference shown.**"))
    return "\n".join(L) + "\n"


def save(clean):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for stage in ("write", "review"):
        for who, X in records(stage).items():
            for n, r in X.items():
                place = os.path.join(OUT, stage, who)
                os.makedirs(place, exist_ok=True)
                with open(os.path.join(RUNS, stage, who, n, "transcript.md"), encoding="utf-8") as f:
                    chat = f.read()
                for name, text in ((f"{n}.cpp", r["source"]), (f"{n}.md", chat)):
                    with open(os.path.join(place, name), "w", encoding="utf-8", newline="\n") as f:
                        f.write(clean(text))
                rows.append({"stage": stage, **{a: b for a, b in r.items() if a != "source"}})
    with open(os.path.join(OUT, "chats.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(clean(json.dumps(r, ensure_ascii=False)) + "\n" for r in rows)
    text = report()
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return text


def check(mode):
    """The programs of the key go through the same test as those of the models."""
    import tempfile
    with open(os.path.join(PLACE, "key", "key2.cpp"), encoding="utf-8") as f:
        five = f.read()
    with open(os.path.join(PLACE, "key", "ship.cpp"), encoding="utf-8") as f:
        ship = f.read()
    middle = "-1.734719155779997037975312432213776628165969307 -0.053806594781158813245541692488060519781377837 0.0000000000000000000000000000002"
    bad = 0
    with tempfile.TemporaryDirectory() as t:
        for task in KEY:
            if task == "energies":                         # its key is in Python with scipy. Here only the numbers go through the comparison
                ok = not compare(task, KEY[task]) and bool(compare(task, {**KEY[task], "levels": [v + 2e-5 for v in KEY[task]["levels"]]}))
                print(f"{task}: {'right (only the comparison)' if ok else 'WRONG'}", flush=True)
                bad += not ok
                continue
            build_it = f"g++ -O3 -march=native -std=c++17 -pthread {task}.cpp -o {task}"
            run = (f"./{task} draw {middle} 1800 1200 20000 counts.bin && echo '{json.dumps(KEY[task])}' > results.json") if task == "ship" else f"./{task} {task} > results.json"
            r = test(ship if task == "ship" else five, os.path.join(t, task), task, mode, (build_it, run))
            bad += not r["solved"]
            print(f"{task}: " + (f"right, {r['seconds']:.0f} s" if r["solved"] else "WRONG: " + said(r)), flush=True)
    print("Send me this output, please." if bad else "All right.")
    return bad


# the models ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["write", "review", "check", "report"])
    ap.add_argument("tasks", nargs="*", help="only these tasks")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    if unknown := set(args.tasks) - set(KEY):
        raise SystemExit(f"There is no task {', '.join(unknown)}. There are: {', '.join(KEY)}")
    from tools.export_runs import clean
    if args.what == "report":
        return print(save(clean) if records("write") else report())
    mode, _ = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))              # nobody can read the answers
    if mode != "bwrap":
        raise SystemExit("This runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    if args.what == "check":
        sys.exit(1 if check(mode) else 0)
    from llm import load_config
    from step5_agent import code_version
    from step6_ideas import make_model
    model = make_model(load_config(), "coder")
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers on port 8081.")
    file, effort = os.path.basename(str(info.get("model_path"))), os.environ["EFFORT"]
    if file.startswith("Nemo"):
        model.sampling, model.extra_body = {}, {"chat_template_kwargs": {"reasoning_effort": effort}}
    who = ("Nano" if file.startswith("Nemo") else file.split("-")[0]) + "_" + effort
    model.client = model.client.with_options(timeout=7200)
    about = {"file": file, "effort": effort, "server": {k: info.get(k) for k in ("build_info", "n_ctx", "total_slots")}, "max_context": CONTEXT, "max_steps": STEPS, "code_version": code_version()}
    texts, chosen = tasks(), args.tasks or list(KEY)
    with open(os.path.join(AGENTS, "prompts", "builder_v1.md" if args.what == "write" else "code_reviewer_v2.md"), encoding="utf-8") as f:
        system = f.read()
    base = os.path.join(RUNS, args.what, who)
    names = [f"{t}_{k}" for t in chosen for k in range(1, TRIES + 1)]
    written = {n: r for X in records("write").values() for n, r in X.items()}
    if args.what == "review":
        if missing := [n for n in names if n not in written]:
            raise SystemExit(f"These programs are not written yet: {', '.join(missing)}")

    def there(n):
        r = read_record(os.path.join(base, n))
        return r is not None and (args.what == "write" or r["checked"] == hash_of(written[n]["source"]))

    def chat(n):
        task, k = n.rsplit("_", 1)
        folder, started, before = os.path.join(base, n), time.time(), written[n]["source"] if args.what == "review" else ""
        work = os.path.join(folder, "work")
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        question, more = texts[task], {}
        if args.what == "review":
            if before:
                with open(os.path.join(work, task + ".cpp"), "w", encoding="utf-8", newline="\n") as f:
                    f.write(before)
            handed_in = f"## {task}.cpp\n\n````\n{before.rstrip()}\n````" if before else f"The file {task}.cpp is missing."
            question, more = f"# The task that he got\n\n{question}\n\n# The file that he has handed in\n\n{handed_in}", {"finish": FINISH}
        r = build(model, system, question, Workshop(work, mode, timeout=LIMIT, ram_gb=2, threads=4, eyes=False, **more), os.path.join(folder, "transcript.md"), max_steps=STEPS, max_context=CONTEXT, max_tokens=32768)
        path, after = os.path.join(work, task + ".cpp"), ""
        if os.path.isfile(path) and not os.path.islink(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                after = f.read()
        r = {"name": n, "task": task, "try": int(k), "who": who, "started": round(started, 1), "date": dt.date.today().isoformat(), **about, **r, "source": after}
        if args.what == "write":
            r["test"] = test(after, os.path.join(folder, "test"), task, mode)
        else:
            words = str(r["said"].get("verdict", "")).lower()
            r |= {"checked": hash_of(before), "changed": after != before, "verdict": "wrong" if "wrong" in words else "right" if "right" in words else "none"}
            r["after"] = test(after, os.path.join(folder, "test"), task, mode) if r["changed"] else written[n]["test"]
        shutil.rmtree(os.path.join(folder, "test"), ignore_errors=True)
        save_record(folder, r)
        return r
    todo = [n for n in names if not there(n)]
    print(f"{who.replace('_', ' ')} {'writes' if args.what == 'write' else 'checks'} {len(names)} programs, {len(names) - len(todo)} are done already", flush=True)
    pool = ThreadPoolExecutor(args.jobs)
    try:
        for i, f in enumerate(as_completed([pool.submit(chat, n) for n in todo]), 1):
            r = f.result()
            if args.what == "write":
                what = "right" if r["test"]["solved"] else "WRONG, " + said(r["test"])[:150]
            else:
                was, now = written[r["name"]]["test"]["solved"], r["after"]["solved"]
                what = f"was {'right' if was else 'wrong'}, says {r['verdict']}, now {'right' if now else 'wrong'}"
            print(f"[{i}/{len(todo)}] {r['name']}: {what}, {r['seconds'] / 60:.0f} min, {r['tokens']:,} tokens, {r['steps']} tool calls" + ("" if r["end"] == "finish" else f", stopped by the {r['end']}"), flush=True)
    except (KeyboardInterrupt, RuntimeError) as x:
        sandbox.stop_all()
        print(f"\n{'Stopped.' if isinstance(x, KeyboardInterrupt) else 'The server does not answer: ' + str(x)[:300]}\nThe same line goes on with what is missing.", flush=True)
        os._exit(1)
    print("\n" + save(clean))


if __name__ == "__main__":
    main()
