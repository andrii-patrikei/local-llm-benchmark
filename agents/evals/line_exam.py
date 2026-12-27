"""The three lines: is Qwen worth a place behind two looks of Muse?

Muse has written 15 hard programs that were really wrong (hard_exam.py and help_exam.py). They go through the checks of the pipeline:
  line 1   Muse, one new chat for each of the 15
  line 2   Muse again, for those that are still wrong. It gets what line 1 has left behind
  line 3   Qwen, for the same programs, from the same state
Lines 2 and 3 get three tries for each program, so that one lucky chat does not decide. As in the pipeline, the checker is told what plain code
sees when it compares the programs of a task: which numbers of this program differ from those that most of the others have. It is not told more.
Plain code tests everything (hard_exam.py). Every chat has 80 tool calls and 85,000 tokens.

  python evals/line_exam.py               # the model on port 8081: Muse does lines 1 and 2, every other model does line 3
  python evals/line_exam.py --report      # only the table
exam.sh lines starts Muse and then Qwen. Ctrl+C ends it, the same line goes on. Results: results/evals/lines_v1/

Rule fixed on Dec 26, before the first run:
- With fewer than 4 stuck programs (wrong after line 1) the test says nothing.
- Qwen gets the third line if it repairs at least 2 stuck programs in at least 2 of 3 tries that Muse repairs in none of its 3 tries.
- If not, a stuck program gets more chats of Muse and no Qwen.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, HERE]
import hard_exam as e  # noqa: E402
import sandbox  # noqa: E402
from builder import Workshop, build  # noqa: E402
from review_exam import FINISH  # noqa: E402

RESULTS, RUNS = os.path.join(AGENTS, "results", "evals"), os.path.join(AGENTS, "runs", "line_exam")
STEPS, TRIES = 80, 3


def programs():
    """Every hard program that Muse has written, as {name, task, lang, text, test}."""
    out = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "hard_v1_Muse*", "tries.jsonl")) + glob.glob(os.path.join(RESULTS, "help_v2_hard_Muse*XXS", "tries.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for r in map(json.loads, f):
                if r.get("from_the_exam"):                # it is in the hard exam already
                    continue
                way = r.get("way", "")
                text = e.source(os.path.join(os.path.dirname(path), "programs", way, r["name"]), r["task"], r["lang"])
                out.append({"name": f"{way or 'hard'}_{r['name']}", "task": r["task"], "lang": r["lang"], "text": text, "test": r["test"]})
    return out


def compare(numbers, task, others):
    """What plain code can say about a program: numbers is its results.json, others are the programs of the same task."""
    sets = []
    for n in (p["test"]["numbers"] for p in others if p["task"] == task and p["test"]["numbers"]):
        same = next((s for s in sets if e.agree(task, s[0], n)), None)
        same.append(n) if same else sets.append([n])
    most = max(sets, key=len, default=[None])
    if len(most) < 2:
        return "The programs of this task do not agree on any result."
    if not numbers:
        return f"His program gives no complete results.json. {len(most)} other programs of this task agree on {json.dumps(most[0])}."
    if e.agree(task, numbers, most[0]):
        return f"{len(most)} other programs of this task agree with him on the numbers in results.json, but the other files that he writes differ from theirs."
    return f"His results.json has {json.dumps(numbers)}, but {len(most)} other programs of this task agree on {json.dumps(most[0])}."


def read(name, line, who, k):
    return e.read_record(os.path.join(RUNS, line, who, f"{name}_{k}"))


def report(first, second):
    """first: the checks of line 1. second: {model: its checks of the stuck programs}."""
    stuck = [r["name"] for r in first if not r["after"]["solved"]]
    L = ["# The three lines: is Qwen worth a place behind Muse?", "", "How it works: [line_exam.py](../../../evals/line_exam.py)", "",
         f"Line 1, one look of Muse: **{len(first) - len(stuck)} of {len(first)}** wrong programs repaired, {len(stuck)} are stuck.", "",
         "| Stuck program | " + " | ".join(second) + " |", "|---|" + "---|" * len(second)]
    wins = {who: {n: sum(r["after"]["solved"] for r in R if r["name"] == n) for n in stuck} for who, R in second.items()}
    L += [f"| {n} | " + " | ".join(f"{wins[who][n]} of {sum(r['name'] == n for r in R)}" for who, R in second.items()) + " |" for n in stuck]
    L += ["| **All tries** | " + " | ".join(f"**{sum(wins[who].values())} of {len(R)}**" for who, R in second.items()) + " |",
          "| Minutes for one try (middle of all) | " + " | ".join(e.middle([r["seconds"] / 60 for r in R], "{:.1f}") for R in second.values()) + " |"]
    muse, qwen = (next((w for w in second if w.lower().startswith(x)), None) for x in ("muse", "qwen"))
    L += ["", "Rule fixed before the first run: Qwen gets the third line if it repairs at least 2 stuck programs in at least 2 of 3 tries that Muse repairs in none of its 3. Fewer than 4 stuck programs say nothing."]
    if len(stuck) < 4:
        L += ["", f"**Only {len(stuck)} programs are stuck: too few to say anything.**"]
    elif muse and qwen and all(len(second[w]) == TRIES * len(stuck) for w in (muse, qwen)):
        only = [n for n in stuck if wins[qwen][n] >= 2 and wins[muse][n] == 0]
        L += ["", f"**Only Qwen repairs {len(only)} of them{' (' + ', '.join(only) + ')' if only else ''}: " + ("Qwen gets the third line.**" if len(only) >= 2 else "no third line for Qwen.**")]
    return "\n".join(L) + "\n"


def save(clean):
    """Everything that is there goes into results/, with the programs that were left behind."""
    out, first, second = os.path.join(RESULTS, "lines_v1"), [], {}
    for path in sorted(glob.glob(os.path.join(RUNS, "*", "*", "*", "record.json"))):
        r = e.read_record(os.path.dirname(path))
        if "after" not in r:
            continue
        first.append(r) if r["line"] == "line1" else second.setdefault(r["who"], []).append(r)
        folder = os.path.join(out, r["line"], r["who"], f"{r['name']}_{r['k']}")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(os.path.dirname(path), "transcript.md"), encoding="utf-8") as f:
            transcript = f.read()
        for name, text in ((e.file_name(r["task"], r["lang"]), r["source"]), ("transcript.md", transcript)):
            with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(clean(text))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "checks.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(clean(json.dumps({a: b for a, b in r.items() if a != "source"}, ensure_ascii=False)) + "\n" for r in first + [r for R in second.values() for r in R])
    text = report(first, second)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", action="store_true", help="only the table")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--context", type=int, default=85000)
    ap.add_argument("--role", default="coder", help="section of config.json")
    args = ap.parse_args()
    from tools.export_runs import clean
    if args.report:
        return print(save(clean))
    mode, note = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))
    print(f"[sandbox] {note}")
    if mode != "bwrap":
        raise SystemExit("This exam runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    from llm import load_config
    from step5_agent import code_version
    from step6_ideas import make_model
    model = make_model(load_config(), args.role)
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers. Start one first.")
    who = re.sub(r"(-\d+-of-\d+)?\.gguf$", "", os.path.basename(str(info.get("model_path")))).split("-")[0]
    about = {"file": os.path.basename(str(info.get("model_path"))), "server": {k: info.get(k) for k in ("build_info", "n_ctx", "total_slots")}, "max_context": args.context, "max_steps": STEPS, "code_version": code_version()}
    every = programs()
    wrong = [p for p in every if not p["test"]["solved"]]
    with open(os.path.join(AGENTS, "prompts", "code_reviewer_v2.md"), encoding="utf-8") as f:
        system = f.read()

    def look(job):
        p, line, k = job
        folder, started, file = os.path.join(RUNS, line, who, f"{p['name']}_{k}"), time.time(), e.file_name(p["task"], p["lang"])
        work = os.path.join(folder, "work")
        e.fill(work, p["task"], p["text"] or None, p["lang"])
        handed_in = f"## {file}\n\n````\n{p['text'].rstrip()}\n````" if p["text"] else f"The file {file} is missing."
        question = (f"# The task that he got\n\n{e.task_text(p['task'], p['lang'])}\n\n# The file that he has handed in\n\n{handed_in}\n\n# What a comparison with other programs says\n\n"
                    f"{compare(p['test']['numbers'], p['task'], every)} The majority is usually right, but not always: work it out yourself. Do not write their numbers into his program.")
        shop = Workshop(work, mode, timeout=e.LIMIT, ram_gb=e.RAM.get(p["task"], 2), threads=e.THREADS, eyes=False, finish=FINISH)
        r = build(model, system, question, shop, os.path.join(folder, "transcript.md"), max_steps=STEPS, max_context=args.context)
        r = {"name": p["name"], "task": p["task"], "lang": p["lang"], "k": k, "line": line, "who": who, "started": round(started, 1), "date": dt.date.today().isoformat(), **about, **r,
             "source": e.source(work, p["task"], p["lang"])}
        e.save_record(folder, r)
        return r

    def run(line, chosen, tries):
        """Every program so many times. Then plain code tests what is new."""
        jobs = [(p, line, k) for k in range(1, tries + 1) for p in chosen]
        todo = [j for j in jobs if read(j[0]["name"], line, who, j[2]) is None]
        print(f"\n[{line}] {who}: {len(jobs)} checks, {len(jobs) - len(todo)} are there already", flush=True)
        pool = ThreadPoolExecutor(args.jobs)
        try:
            for n, f in enumerate(as_completed([pool.submit(look, j) for j in todo]), 1):
                r = f.result()
                print(f"[{n}/{len(todo)}] {r['name']}_{r['k']}: done, {r['seconds'] / 60:.1f} min, {r['tokens']:,} tokens, {r['steps']} tool calls" + ("" if r["end"] == "finish" else f", stopped by the {r['end']}"), flush=True)
        except (KeyboardInterrupt, RuntimeError) as x:
            sandbox.stop_all()
            print(f"\n{'Stopped.' if isinstance(x, KeyboardInterrupt) else 'The server does not answer: ' + str(x)[:300]}\nThe same line goes on with what is missing.", flush=True)
            os._exit(1)
        pool.shutdown()
        done = []
        for p, _, k in jobs:
            r = read(p["name"], line, who, k)
            if "after" not in r:
                folder = os.path.join(RUNS, line, who, f"{p['name']}_{k}")
                r["after"] = e.test(r["source"], os.path.join(folder, "test"), p["task"], p["lang"], mode)
                e.save_record(folder, r)
            print(f"{p['name']}_{k}: " + ("repaired" if r["after"]["solved"] else f"still wrong. {e.said_wrong(r['after'])[:200]}"), flush=True)
            done.append(r)
        return done

    if who.lower().startswith("muse"):
        run("line1", wrong, 1)
    first = {r["name"]: r for path in glob.glob(os.path.join(RUNS, "line1", "*", "*", "record.json")) if "after" in (r := e.read_record(os.path.dirname(path)))}
    if len(first) < len(wrong):
        raise SystemExit("Line 1 is not finished. Start this with Muse first.")
    stuck = [{**p, "text": first[p["name"]]["source"], "test": first[p["name"]]["after"]} for p in wrong if not first[p["name"]]["after"]["solved"]]
    run("again", stuck, TRIES)
    print(f"\n{save(clean)}\nSave it: git add results && git commit -m 'Three lines: {who}' && git pull --rebase && git push")


if __name__ == "__main__":
    main()
