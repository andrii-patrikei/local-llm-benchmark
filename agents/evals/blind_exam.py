"""Does Nano cover blind spots of Muse? 12 new tasks that are easy to misread, blind_tasks/tasks.md

The danger is not a program that fails, and not two programs that differ: plain code sees both. The danger is two programs that agree on a WRONG
number. So every model solves every task 3 times in Python, each time in a new chat, only from the text. Then plain code looks at all pairs:
  Muse + Muse    what the pipeline does today
  Muse + Nano    the second program comes from another model
and counts how often both have finished and have exactly the same wrong numbers ("false green light").

  bash blind.sh             # Muse on xhigh, Muse on medium, then Nano if there is something to cover
  bash blind.sh check       # first, no model: are the answers right on this PC?
  bash blind.sh report      # only the table

80 tool calls and 85,000 tokens for one chat, 3 chats. Results: results/evals/blind_v1/
The answers were worked out by Claude in two programs (key/key.py, key/key.cpp), all 60 numbers agree. No model has seen the tasks before the first run.

Rules, fixed on Dec 29 before the first run, for Muse on xhigh and on medium, each for itself:
- Every task counts from 0 to 1: the share of its pairs with a false green light. The sum over the 12 tasks is the number of blind spots.
- Below 1 for Muse + Muse: hardly any blind spots here, so there is nothing to cover, and the exam says nothing about Nano. If both levels are below 1, Nano does not start.
- Else Nano covers them if Muse + Nano has at most half as many.
12 tasks are few: only a large difference means something.
"""
import argparse
import datetime as dt
import glob
import itertools
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, HERE]
import sandbox  # noqa: E402
from builder import Workshop, build  # noqa: E402
from hard_exam import read_record, save_record  # noqa: E402

PLACE = os.path.join(HERE, "blind_tasks")
RUNS, OUT = os.path.join(AGENTS, "runs", "blind_exam"), os.path.join(AGENTS, "results", "evals", "blind_v1")
TRIES, STEPS, CONTEXT, LIMIT = 3, 80, 85000, 120
LEVELS = ["Muse_xhigh", "Muse_medium"]


def read(name):
    with open(os.path.join(PLACE, name), encoding="utf-8") as f:
        return f.read()


KEY = json.loads(read("answers.json"))


def tasks():
    """{name: the whole text}"""
    out = {}
    for part in re.split(r"^# ", read("tasks.md"), flags=re.M)[1:]:
        head, body = part.split("\n", 1)
        name, seed = head.split(" | ")
        out[name] = body.strip() + "\n\n" + (read("ending.md").replace("{seed}", seed) if seed != "0" else "") + read("rules.md")
    return out


def run_program(text, folder, mode):
    """What a program writes in an empty folder: (its numbers or None, what is wrong with the run)"""
    import shutil
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    with open(os.path.join(folder, "solve.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    rc, _, err, info = Workshop(folder, mode, timeout=LIMIT, ram_gb=2, threads=2).command("python3 solve.py", niceness=0)
    if rc != 0:
        return None, err.strip()[-200:] or "stopped"
    try:
        path = os.path.join(folder, "results.json")
        if os.path.islink(path):
            return None, "results.json is a link"
        with open(path, encoding="utf-8") as f:
            return json.load(f), ""
    except (OSError, ValueError) as e:
        return None, f"results.json: {type(e).__name__}"


def judge(task, numbers):
    """The numbers of the task as whole numbers, or None if one is missing"""
    try:
        got = {k: numbers[k] for k in KEY[task]}
        return {k: int(v) for k, v in got.items()} if all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == int(v) for v in got.values()) else None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def state(r):
    """right, wrong (finished, with complete numbers) or open (plain code sees that something is missing)"""
    if r["numbers"] is None or r["end"] != "finish":
        return "open"
    return "right" if r["numbers"] == KEY[r["task"]] else "wrong"


def records():
    out = {}
    for path in sorted(glob.glob(os.path.join(RUNS, "*", "*", "record.json"))):
        r = read_record(os.path.dirname(path))
        out.setdefault(r["who"], []).append(r)
    return out


def pairs(A, B):
    """{task: (false green light, right green light, no green light) as shares of all pairs}. A is B: every pair of two different programs once."""
    out = {}
    for task in KEY:
        a, b = [r for r in A if r["task"] == task], [r for r in B if r["task"] == task]
        P = list(itertools.combinations(a, 2)) if A is B else list(itertools.product(a, b))
        if P:
            false = sum(state(x) == state(y) == "wrong" and x["numbers"] == y["numbers"] for x, y in P)
            good = sum(state(x) == state(y) == "right" for x, y in P)
            out[task] = (false / len(P), good / len(P), (len(P) - false - good) / len(P))
    return out


def blind(A, B):
    return sum(x[0] for x in pairs(A, B).values())


def complete(X):
    return len(X) == TRIES * len(KEY)


def report():
    R = records()
    if not R:
        return "Nothing is there yet.\n"
    who = [w for w in LEVELS if w in R] + sorted(w for w in R if w not in LEVELS)
    L = ["# Does Nano cover blind spots of Muse?", "", "12 new tasks that are easy to misread, 3 programs of each model for every task. How it works and the rules: [blind_exam.py](../../../evals/blind_exam.py)", "",
         "Right programs. In brackets: finished but wrong, the dangerous kind.", "", "| Task | " + " | ".join(w.replace("_", " ") for w in who) + " |", "|---|" + "---|" * len(who)]

    def cell(X):
        n = {s: sum(state(r) == s for r in X) for s in ("right", "wrong", "open")}
        return f"{n['right']} of {len(X)}" + (f" ({n['wrong']})" if n["wrong"] else "") if X else "-"
    L += [f"| {t} | " + " | ".join(cell([r for r in R[w] if r["task"] == t]) for w in who) + " |" for t in KEY]
    L += ["| **All** | " + " | ".join(f"**{cell(R[w])}**" for w in who) + " |",
          "| Minutes for one program (middle) | " + " | ".join(f"{statistics.median(r['seconds'] / 60 for r in R[w]):.1f}" for w in who) + " |",
          "| Tokens for one program (middle) | " + " | ".join(f"{statistics.median(r['tokens'] for r in R[w]):,.0f}" for w in who) + " |", "",
          "Pairs of programs, summed over the 12 tasks:", "", "| Pair | **False green light** | Right green light | They differ or one is not finished |", "|---|---|---|---|"]
    nano = next((R[w] for w in who if w.startswith("Nano")), None)
    for w in who:
        for name, B in ((f"{w} + {w}", R[w]), *([(f"{w} + Nano", nano)] if nano and w in LEVELS else [])):
            s = [sum(x) for x in zip(*pairs(R[w], B).values())]
            if s:
                L.append(f"| {name.replace('_', ' ')} | **{s[0]:.1f}** | {s[1]:.1f} | {s[2]:.1f} |")
    L.append("")
    for w in LEVELS:
        if w not in R or not complete(R[w]):
            L.append(f"{w.replace('_', ' ')}: not finished, no verdict.")
            continue
        own = blind(R[w], R[w])
        if own < 1:
            L.append(f"**{w.replace('_', ' ')}: {own:.1f} blind spots, below 1: hardly anything to cover, so nothing is said about Nano.**")
        elif not nano or not complete(nano):
            L.append(f"{w.replace('_', ' ')}: {own:.1f} blind spots. Nano is not finished, no verdict.")
        else:
            both = blind(R[w], nano)
            L.append(f"**{w.replace('_', ' ')}: {own:.1f} blind spots with itself, {both:.1f} with Nano: by the rule Nano {'covers them' if both <= own / 2 else 'does not cover them'}.**")
    L += ["", "All finished but wrong programs:", ""]
    bad = [f"- {w.replace('_', ' ')}, {r['task']} {r['try']}: " + ", ".join(f"{k} {v} (right: {KEY[r['task']][k]})" for k, v in r["numbers"].items() if v != KEY[r["task"]][k]) for w in who for r in R[w] if state(r) == "wrong"]
    return "\n".join(L + (bad or ["- none"])) + "\n"


def save(clean):
    os.makedirs(OUT, exist_ok=True)
    rows = [r for X in records().values() for r in X]
    for r in rows:
        place = os.path.join(OUT, r["who"])
        os.makedirs(place, exist_ok=True)
        with open(os.path.join(place, f"{r['task']}_{r['try']}.py"), "w", encoding="utf-8", newline="\n") as f:
            f.write(clean(r["source"]))
        if state(r) != "right":
            with open(os.path.join(RUNS, r["who"], f"{r['task']}_{r['try']}", "transcript.md"), encoding="utf-8") as f, open(os.path.join(place, f"{r['task']}_{r['try']}.md"), "w", encoding="utf-8", newline="\n") as g:
                g.write(clean(f.read()))
    with open(os.path.join(OUT, "tries.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(clean(json.dumps({a: b for a, b in r.items() if a != "source"}, ensure_ascii=False)) + "\n" for r in rows)
    text = report()
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="run", choices=["run", "check", "report", "needed"], help="needed: exit code 0 if Muse has blind spots that Nano could cover")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    from tools.export_runs import clean
    if args.what == "report":
        return print(save(clean) if records() else report())
    if args.what == "needed":
        R = records()
        sys.exit(0 if any(blind(R[w], R[w]) >= 1 for w in LEVELS if w in R) else 1)
    mode, _ = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))              # nobody can read the answers
    if mode != "bwrap":
        raise SystemExit("This runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    if args.what == "check":
        import tempfile
        with open(os.path.join(PLACE, "key", "key.py"), encoding="utf-8") as f:
            text = f.read().replace("print(json.dumps({k: f() for k, f in ALL.items()}, indent=1))", "json.dump({k: f() for k, f in ALL.items()}, open('results.json', 'w'))")
        with tempfile.TemporaryDirectory() as t:
            got, problem = run_program(text, os.path.join(t, "work"), mode)
        print("All 12 answers are right on this PC too." if got == KEY else f"Something differs, send me this: {problem or got}")
        sys.exit(got != KEY)
    from help_exam import instructions
    from llm import load_config
    from step5_agent import code_version
    from step6_ideas import make_model
    model = make_model(load_config(), "coder")
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers on port 8081.")
    file = os.path.basename(str(info.get("model_path")))
    if file.startswith("Nemo"):
        effort = os.environ.get("EFFORT", "high")
        model.sampling, model.extra_body = {}, {"chat_template_kwargs": {"reasoning_effort": effort}}
        who = f"Nano_{effort}"
    else:
        effort = os.environ.get("EFFORT", "medium")
        who = f"{file.split('-')[0]}_{effort}"
    model.client = model.client.with_options(timeout=5400)
    about = {"file": file, "effort": effort, "server": {k: info.get(k) for k in ("build_info", "n_ctx", "total_slots")}, "max_context": CONTEXT, "max_steps": STEPS, "code_version": code_version()}
    texts, system = tasks(), instructions("short")

    def write(job):
        task, k = job
        folder, started = os.path.join(RUNS, who, f"{task}_{k}"), time.time()
        work = os.path.join(folder, "work")
        import shutil
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        r = build(model, system, texts[task], Workshop(work, mode, timeout=LIMIT, ram_gb=2, threads=2, eyes=False), os.path.join(folder, "transcript.md"), max_steps=STEPS, max_context=CONTEXT)
        path = os.path.join(work, "solve.py")
        text = ""
        if os.path.isfile(path) and not os.path.islink(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        got, problem = run_program(text, os.path.join(folder, "test"), mode) if text else (None, "there is no solve.py")
        r = {"task": task, "try": k, "who": who, "started": round(started, 1), "date": dt.date.today().isoformat(), **about, **r, "numbers": judge(task, got), "problem": problem, "source": text}
        save_record(folder, r)
        return r
    jobs = [(t, k) for k in range(1, TRIES + 1) for t in KEY]
    todo = [j for j in jobs if read_record(os.path.join(RUNS, who, f"{j[0]}_{j[1]}")) is None]
    print(f"{who.replace('_', ' ')} writes {len(jobs)} programs, {len(jobs) - len(todo)} are there already", flush=True)
    pool = ThreadPoolExecutor(args.jobs)
    try:
        for n, f in enumerate(as_completed([pool.submit(write, j) for j in todo]), 1):
            r = f.result()
            print(f"[{n}/{len(todo)}] {r['task']}_{r['try']}: {state(r)}, {r['seconds'] / 60:.1f} min, {r['tokens']:,} tokens, {r['steps']} tool calls" + ("" if r["end"] == "finish" else f", stopped by the {r['end']}")
                  + (f", {r['problem'][:120]}" if r["problem"] else ""), flush=True)
    except (KeyboardInterrupt, RuntimeError) as x:
        sandbox.stop_all()
        print(f"\n{'Stopped.' if isinstance(x, KeyboardInterrupt) else 'The server does not answer: ' + str(x)[:300]}\nThe same line goes on with what is missing.", flush=True)
        os._exit(1)
    print("\n" + save(clean))


if __name__ == "__main__":
    main()
