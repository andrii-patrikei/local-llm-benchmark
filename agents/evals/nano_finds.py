"""Does another model find what Muse has missed?

The 9 hard programs that Muse has finished and called right, and that were wrong (Dec 24 to 27, medium: hard_exam.py and help_exam.py). The model on
port 8081 checks each of them once, in a new chat. It gets the task and the program, and it is NOT told that there is a mistake. It may repair the
program. Then plain code tests it, right after each check.

  bash nano_finds.sh             # Nano (servers/pc/start_nano.sh) checks them
  bash nano_finds.sh muse        # Muse checks the same 9, for comparison
  EFFORT=xhigh bash nano_finds.sh muse     # Muse with much more thinking
  bash nano_finds.sh nano right  # the second part: 9 programs that ARE right. Also with muse
  bash nano_finds.sh report      # only the tables

The same text for the checker as in the hard exam (code_reviewer_v2.md), 80 tool calls, 85,000 tokens for one chat, 3 chats. Ctrl+C at any time, the same
line goes on with what is missing. Results: results/evals/nano_finds/

Rule, fixed on Dec 29 before the first run: Nano gets a place as second checker if it repairs at least 2 programs that Muse does not repair here.
One look for each is little, so a difference of 1 is luck.
Result (Dec 29): Nano 9 of 9, Muse 6 of 9 on medium. By the rule Nano gets the place.

Second part, rule fixed on Dec 29 before its first run: 9 right programs of Muse, for the same tasks and languages. The checker does not know that they
are right. Nano loses its place if it breaks 2 or more of them.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, HERE]
import hard_exam as e  # noqa: E402
import sandbox  # noqa: E402
from builder import Workshop, build  # noqa: E402
from review_exam import FINISH  # noqa: E402

RESULTS, RUNS = os.path.join(AGENTS, "results", "evals"), os.path.join(AGENTS, "runs", "nano_finds")
OUT = os.path.join(RESULTS, "nano_finds")
STEPS, MISREAD = 80, 318090417
SOURCES = {"hard": "hard_v1_Muse*XXS", "help": "help_v2_hard_Muse*XXS", "room": "help_v2_hard_Muse*XXS_room"}


def programs():
    """What Muse has finished although it was wrong. The misread ones come first."""
    out = []
    for source, pattern in SOURCES.items():
        for path in glob.glob(os.path.join(RESULTS, pattern, "tries.jsonl")):
            with open(path, encoding="utf-8") as f:
                for r in map(json.loads, f):
                    if r.get("from_the_exam") or r["end"] != "finish" or r["test"]["solved"]:
                        continue
                    way = r.get("way", "")
                    text = e.source(os.path.join(os.path.dirname(path), "programs", way, r["name"]), r["task"], r["lang"])
                    if text:
                        out.append({"name": "_".join(x for x in (source, way, r["name"]) if x), "task": r["task"], "lang": r["lang"], "text": text, "test": r["test"]})
    return sorted(out, key=lambda p: (not misread(p), p["name"]))


def right_programs():
    """As many right programs of Muse as there are wrong ones, for the same tasks and languages, always the same ones."""
    need, out = Counter((p["task"], p["lang"]) for p in programs()), []
    for source, pattern in SOURCES.items():
        for path in glob.glob(os.path.join(RESULTS, pattern, "tries.jsonl")):
            with open(path, encoding="utf-8") as f:
                for r in map(json.loads, f):
                    key, way = (r["task"], r["lang"]), r.get("way", "")
                    if r.get("from_the_exam") or not r["test"]["solved"] or need[key] == 0:
                        continue
                    text = e.source(os.path.join(os.path.dirname(path), "programs", way, r["name"]), *key)
                    if text:
                        need[key] -= 1
                        out.append({"name": "right_" + "_".join(x for x in (source, way, r["name"]) if x), "task": r["task"], "lang": r["lang"], "text": text, "test": r["test"]})
    return out


def short(who):
    return who.split("-")[0] + (" xhigh" if who.endswith("_xhigh") else " high" if who.endswith("_high") else "")


def misread(p):
    return (p["test"].get("numbers") or {}).get("total") == MISREAD


def records():
    """{model: {program: record}}"""
    out = {}
    for path in sorted(glob.glob(os.path.join(RUNS, "*", "*", "record.json"))):
        r = e.read_record(os.path.dirname(path))
        if "after" in r:
            out.setdefault(r["who"], {})[r["name"]] = r
    return out


def outcome(r):
    if r["name"].startswith("right_"):
        return "**BROKEN**" if not r["after"]["solved"] else "false alarm, still right" if r["verdict"] == "wrong" else "left alone"
    return "**repaired**" if r["after"]["solved"] else "seen, not repaired" if r["verdict"] == "wrong" else "missed"


def report():
    P, every = programs(), records()
    R = {w: X for w, Y in every.items() if (X := {n: r for n, r in Y.items() if not n.startswith("right_")})}
    if not R:
        return "Nothing is checked yet.\n" + second_part(every)
    who = sorted(R, key=lambda w: not w.startswith("Nemo"))
    L = ["# Does another model find what Muse has missed?", "", f"{len(P)} programs that Muse called right and that were wrong. How it works and the rule: [nano_finds.py](../../../evals/nano_finds.py)", "",
         "| Program | What is wrong | " + " | ".join(map(short, who)) + " |", "|---|---|" + "---|" * len(who)]
    for p in P:
        what = "misread: water points instead of the sum of the counts" if misread(p) else e.said_wrong(p["test"])[:90].replace("|", "/")
        L.append(f"| {p['name']} | {what} | " + " | ".join(outcome(R[w][p["name"]]) if p["name"] in R[w] else "-" for w in who) + " |")

    def line(name, f):
        L.append(f"| **{name}** | | " + " | ".join(str(f(list(R[w].values()))) for w in who) + " |")
    line("Repaired", lambda X: f"{sum(r['after']['solved'] for r in X)} of {len(X)}")
    line("Minutes for one check (middle)", lambda X: e.middle([r["seconds"] / 60 for r in X], "{:.1f}"))
    line("Tokens for one check (middle)", lambda X: e.middle([r["tokens"] for r in X]))
    nano, muse = (next((R[w] for w in who if w.startswith(x) and not w.endswith("high")), {}) for x in ("Nemo", "Muse"))
    L.append("")
    if len(nano) == len(muse) == len(P):
        only = [n for n in nano if nano[n]["after"]["solved"] and not muse[n]["after"]["solved"]]
        other = [n for n in nano if muse[n]["after"]["solved"] and not nano[n]["after"]["solved"]]
        L.append(f"**Only Nano repairs {len(only)}, only Muse {len(other)}: {'Nano gets a place as second checker' if len(only) >= 2 else 'no place for Nano as second checker'}.**")
    else:
        L.append("No verdict yet, it needs all checks of Nano and of Muse.")
    return "\n".join(L) + "\n" + second_part(every)


def second_part(every):
    R = {w: X for w, Y in every.items() if (X := {n: r for n, r in Y.items() if n.startswith("right_")})}
    if not R:
        return ""
    P, who = right_programs(), sorted(R, key=lambda w: not w.startswith("Nemo"))
    L = ["", "## Does it leave right programs alone?", "", "| Program | " + " | ".join(map(short, who)) + " |", "|---|" + "---|" * len(who)]
    L += [f"| {p['name']} | " + " | ".join(outcome(R[w][p["name"]]) if p["name"] in R[w] else "-" for w in who) + " |" for p in P]
    broken = {w: sum(not r["after"]["solved"] for r in R[w].values()) for w in who}
    L += ["| **Broken** | " + " | ".join(f"{broken[w]} of {len(R[w])}" for w in who) + " |",
          "| **Called wrong although right** | " + " | ".join(str(sum(r["verdict"] == "wrong" for r in R[w].values())) for w in who) + " |", ""]
    nano = next((w for w in who if w.startswith("Nemo")), None)
    if nano and (broken[nano] >= 2 or len(R[nano]) == len(P)):
        L.append(f"**Nano has broken {broken[nano]}: it {'loses' if broken[nano] >= 2 else 'keeps'} its place as second checker.**")
    return "\n".join(L) + "\n"


def save(clean):
    os.makedirs(OUT, exist_ok=True)
    rows = [r for X in records().values() for r in X.values()]
    for r in rows:
        place = os.path.join(OUT, r["who"], r["name"])
        os.makedirs(place, exist_ok=True)
        with open(os.path.join(RUNS, r["who"], r["name"], "transcript.md"), encoding="utf-8") as f:
            chat = f.read()
        for name, text in ((e.file_name(r["task"], r["lang"]), r["source"]), ("transcript.md", chat)):
            with open(os.path.join(place, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(clean(text))
    with open(os.path.join(OUT, "checks.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(clean(json.dumps({a: b for a, b in r.items() if a != "source"}, ensure_ascii=False)) + "\n" for r in rows)
    text = report()
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--right", action="store_true", help="the second part: right programs")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--context", type=int, default=85000)
    args = ap.parse_args()
    from tools.export_runs import clean
    if args.report:
        return print(save(clean) if records() else report())
    mode, note = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))              # nobody can read the answers
    if mode != "bwrap":
        raise SystemExit("This runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    from llm import load_config
    from step5_agent import code_version
    from step6_ideas import make_model
    model = make_model(load_config(), "coder")
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers on port 8081.")
    who = re.sub(r"(-\d+-of-\d+)?\.gguf$", "", os.path.basename(str(info.get("model_path"))))
    if who.startswith("Nemo"):
        model.sampling, model.extra_body = {}, {"chat_template_kwargs": {"reasoning_effort": os.environ.get("EFFORT", "high")}}
    elif os.environ.get("EFFORT", "medium") != "medium":
        who += "_" + os.environ["EFFORT"]
    model.client = model.client.with_options(timeout=5400)                      # a long answer of a slow model
    about = {"server": {k: info.get(k) for k in ("build_info", "n_ctx", "total_slots")}, "max_context": args.context, "max_steps": STEPS, "code_version": code_version()}
    with open(os.path.join(AGENTS, "prompts", "code_reviewer_v2.md"), encoding="utf-8") as f:
        system = f.read()

    def look(p):
        folder, started, file = os.path.join(RUNS, who, p["name"]), time.time(), e.file_name(p["task"], p["lang"])
        work = os.path.join(folder, "work")
        e.fill(work, p["task"], p["text"], p["lang"])
        question = f"# The task that he got\n\n{e.task_text(p['task'], p['lang'])}\n\n# The file that he has handed in\n\n## {file}\n\n````\n{p['text'].rstrip()}\n````"
        shop = Workshop(work, mode, timeout=e.LIMIT, ram_gb=e.RAM.get(p["task"], 2), threads=e.THREADS, eyes=False, finish=FINISH)
        r = build(model, system, question, shop, os.path.join(folder, "transcript.md"), max_steps=STEPS, max_context=args.context)
        words, after = str(r["said"].get("verdict", "")).lower(), e.source(work, p["task"], p["lang"])
        r = {"name": p["name"], "task": p["task"], "lang": p["lang"], "who": who, "started": round(started, 1), "date": dt.date.today().isoformat(), **about, **r,
             "verdict": "wrong" if "wrong" in words else "right" if "right" in words else "none", "changed": after != p["text"], "source": after}
        r["after"] = e.test(after, os.path.join(folder, "test"), p["task"], p["lang"], mode) if r["changed"] else p["test"]
        e.save_record(folder, r)
        return r
    P = right_programs() if args.right else programs()
    there = {n: r for n, r in records().get(who, {}).items() if n in {p['name'] for p in P}}
    todo = [p for p in P if p["name"] not in there]
    print(f"{who} checks {len(P)} programs, {len(there)} are done already", flush=True)
    pool = ThreadPoolExecutor(args.jobs)
    try:
        for n, f in enumerate(as_completed([pool.submit(look, p) for p in todo]), 1):
            r = f.result()
            print(f"[{n}/{len(todo)}] {r['name']}: {outcome(r).strip('*')}, {r['seconds'] / 60:.1f} min, {r['tokens']:,} tokens, {r['tokens'] / max(r['model_seconds'], 0.1):.0f} t/s, {r['steps']} tool calls"
                  + ("" if r["end"] == "finish" else f", stopped by the {r['end']}"), flush=True)
    except (KeyboardInterrupt, RuntimeError) as x:
        sandbox.stop_all()
        print(f"\n{'Stopped.' if isinstance(x, KeyboardInterrupt) else 'The server does not answer: ' + str(x)[:300]}\nThe same line goes on with what is missing.", flush=True)
        os._exit(1)
    print("\n" + save(clean))


if __name__ == "__main__":
    main()
