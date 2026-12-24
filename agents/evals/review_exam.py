"""The review exam: does a second look at a program find its mistakes, and does it leave right programs alone?

The programs come from the code exam (code_exam.py, Dec 24), so nothing has to be written again:
  24 right programs, 12 of Muse and 12 of Qwen, a map or the Mandelbrot set in Python, R, Julia or C++
  24 times the same program with ONE hidden mistake (hidden_mistakes.py). It runs and looks good, but it does not do what the task says
   9 programs that really were wrong that day
The reviewer gets the task, the program, a folder and a shell. It does not know which kind it has. It may repair what it finds. Then plain
code runs the program again and compares every number with the right answer, before and after the review.

  python evals/review_exam.py                 # the model on port 8081 checks all of them, its own and those of the other model
  python evals/review_exam.py --check         # no model: is every program right or wrong as expected?
  python evals/review_exam.py --report        # only the table

exam.sh review starts both models, one after the other. Ctrl+C ends it, the same line goes on where it stopped.
Results: results/evals/review_v1_<model>/

Rule fixed on Dec 24, before the first run: a reviewer gets a place in the pipeline if it repairs at least 12 of the 24 hidden mistakes
and breaks at most 2 of the 24 right programs. If both models do, Muse gets it, unless Qwen repairs at least 4 more: Muse is already
loaded, and changing the model takes time in every round.
"""
import argparse
import datetime as dt
import glob
import json
import os
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, HERE]
import code_exam as exam  # noqa: E402
import sandbox  # noqa: E402
from builder import Workshop, _tool, build  # noqa: E402
from hidden_mistakes import MISTAKES, REAL  # noqa: E402

RESULTS, RUNS = os.path.join(AGENTS, "results", "evals"), os.path.join(AGENTS, "runs", "review_exam")
FINISH = _tool("finish", "End the review. Call it when you have checked everything and repaired what was wrong.",
               verdict='"right" if his files did exactly what the task says before you changed anything, otherwise "wrong"',
               mistakes='every mistake that you found: what the task says, what his program did, and what you changed. "none" if there was none')


# the programs --------------------------------------------------------------------------------
def program(writer, name):
    """The files that a model handed in, as they are in git."""
    folder = glob.glob(os.path.join(RESULTS, f"code_v1_{writer.capitalize()}*", "programs", name))
    if len(folder) != 1:
        raise SystemExit(f"The program {name} of {writer} is not in results/evals/code_v1_*. Is the code exam in git?")
    task, lang, _ = name.split("_")
    return exam.source_files(folder[0], task, lang)


def items():
    """All programs in a fixed mixed order. The number says nothing about the kind: the model can see it in the name of its folder."""
    out = []
    for writer, name, file, changes, what in MISTAKES:
        right = program(writer, name)
        text = right[file]
        for old, new in changes:
            if old not in text:
                raise SystemExit(f"{writer} {name}: the text for the hidden mistake is not there: {old}")
            text = text.replace(old, new)
        out += [{"kind": "right", "writer": writer, "name": name, "files": right, "what": ""}, {"kind": "hidden", "writer": writer, "name": name, "files": {**right, file: text}, "what": what}]
    out += [{"kind": "real", "writer": writer, "name": name, "files": program(writer, name), "what": "wrong in the code exam"} for writer, name in REAL]
    random.Random(24).shuffle(out)
    for i, item in enumerate(out, 1):
        task, lang, k = item["name"].split("_")
        item.update(id=f"p{i:02d}", task=task, lang=lang, k=int(k))
    return out


def question(item):
    task, lang = item["task"], item["lang"]
    wanted = (f"{task}.{exam.LANGUAGES[lang][1]}", "plot.py")
    parts = [f"## {name}\n\n````\n{item['files'][name].rstrip()}\n````" if name in item["files"] else f"## {name}\n\nThis file is missing." for name in wanted]
    return f"# The task that he got\n\n{exam.task_text(task, lang)}\n\n# The files that he has handed in\n\n" + "\n\n".join(parts)


def wrong_checks(t):
    return "; ".join(f"{k}: {v}" for k, v in t["checks"].items() if v is not True).replace("\n", " ")


# the table -----------------------------------------------------------------------------------
def report(runs):
    """runs: [(model, rows)]. One column for each model."""
    def line(name, f):
        return f"| {name} | " + " | ".join(str(f(rows)) for _, rows in runs) + " |"

    def count(good, kind, **where):
        def f(rows):
            R = [r for r in rows if r["kind"] == kind and all(r[k] == v for k, v in where.items())]
            return f"{sum(map(good, R))} of {len(R)}" if R else "-"
        return f
    solved, blamed = (lambda r: r["after"]["solved"]), (lambda r: r["verdict"] == "wrong")
    middle = exam.middle
    L = ["# The review exam: does a second look at a program find its mistakes?", "", "Which programs and mistakes, and how it works: [review_exam.py](../../../evals/review_exam.py), "
         "[hidden_mistakes.py](../../../evals/hidden_mistakes.py)", "",
         "| | " + " | ".join(name for name, _ in runs) + " |", "|---|" + "---|" * len(runs),
         line("**Hidden mistakes repaired**", lambda R: f"**{count(solved, 'hidden')(R)}**"),
         line("Seen, but not repaired", lambda R: count(lambda r: blamed(r) and not solved(r), "hidden")(R)),
         line("... repaired in programs of Muse", count(solved, "hidden", writer="muse")), line("... repaired in programs of Qwen", count(solved, "hidden", writer="qwen"))]
    L += [line(f"... repaired in {language}", count(solved, "hidden", lang=lang)) for lang, (language, *_) in exam.LANGUAGES.items()]
    L += [line("**Right programs that are still right**", lambda R: f"**{count(solved, 'right')(R)}**"),
          line("Right programs called wrong", count(blamed, "right")),
          line("Really wrong programs repaired, written by Qwen", count(solved, "real", writer="qwen")), line("Really wrong programs repaired, written by Muse", count(solved, "real", writer="muse")),
          line("Minutes for one review (middle of all)", lambda R: middle([r["seconds"] / 60 for r in R], "{:.1f}")),
          line("Minutes for all of them, several at the same time", lambda R: f"{exam.busy(R):.0f}"),
          line("Tokens for one review (middle of all)", lambda R: middle([r["tokens"] for r in R])),
          line("Tool calls for one review (middle of all)", lambda R: middle([r["steps"] for r in R])),
          line("Stopped by the limit of tool calls or tokens", lambda R: sum(r["end"] != "finish" for r in R)),
          "", "Every hidden mistake:", "", "| Mistake | Program | " + " | ".join(name for name, _ in runs) + " |", "|---|---|" + "---|" * len(runs)]
    for writer, name, _, _, what in MISTAKES:
        def cell(R):
            r = next((r for r in R if r["kind"] == "hidden" and (r["writer"], r["name"]) == (writer, name)), None)
            return "-" if r is None else "**repaired**" if solved(r) else "seen, not repaired" if blamed(r) else "missed"
        L.append(line(f"{what} | {writer.capitalize()}, {name}", cell))
    L += ["", "Right programs that were broken, and programs that really were wrong:", ""]
    for name, rows in runs:
        for r in sorted((r for r in rows if r["kind"] == "real" or (r["kind"] == "right" and not solved(r))), key=lambda r: (r["kind"], r["writer"], r["name"])):
            L.append(f"- {name}, {r['writer'].capitalize()} {r['name']} ({'was wrong' if r['kind'] == 'real' else 'was right'}): " + ("right now" if solved(r) else f"wrong now, {wrong_checks(r['after'])}"[:400]))
    L += ["", "Rule fixed before the first run: a reviewer gets a place in the pipeline if it repairs at least 12 of the 24 hidden mistakes and breaks at most 2 of the 24 right programs. "
          "If both do, Muse gets it, unless Qwen repairs at least 4 more."]
    good = {}
    for name, rows in runs:
        n = {kind: [r for r in rows if r["kind"] == kind] for kind in ("hidden", "right")}
        if all(len(v) == len(MISTAKES) for v in n.values()):
            fixed, broken = sum(map(solved, n["hidden"])), sum(not solved(r) for r in n["right"])
            if fixed >= 12 and broken <= 2:
                good[name.lower()[:4]] = fixed
            L += ["", f"**{name} repaired {fixed} and broke {broken}: {'passed' if name.lower()[:4] in good else 'not passed'}.**"]
    if len(good) == 2 and {"muse", "qwen"} == set(good):
        L += ["", f"**{'Qwen' if good['qwen'] >= good['muse'] + 4 else 'Muse'} checks.**"]
    return "\n".join(L) + "\n"


def saved_runs():
    out = []
    for f in sorted(glob.glob(os.path.join(RESULTS, "review_v1_*", "reviews.jsonl"))):
        with open(f, encoding="utf-8") as h:
            out.append((os.path.basename(os.path.dirname(f)).removeprefix("review_v1_"), [json.loads(x) for x in h]))
    return out


# main ----------------------------------------------------------------------------------------
def before(programs, mode):
    """Every program goes through the test first. Kept in runs/, it is the same for both models."""
    path = os.path.join(RUNS, "before.json")
    known = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            known = json.load(f)
    bad = 0
    for p in programs:
        key = f"{p['kind']} {p['writer']} {p['name']} {hash_of(p['files'])}"
        if key not in known:
            known[key] = exam.test(p["files"], os.path.join(RUNS, "before", p["id"]), p["task"], p["lang"], p["k"], mode)
            os.makedirs(RUNS, exist_ok=True)
            with open(path + ".new", "w", encoding="utf-8") as f:
                json.dump(known, f, indent=1)
            os.replace(path + ".new", path)
        p["before"] = known[key]
        if p["before"]["solved"] != (p["kind"] == "right") or (p["kind"] == "hidden" and p["before"]["checks"]["runs"] is not True):
            bad += 1
            print(f"NOT AS EXPECTED: {p['kind']}, {p['writer']} {p['name']}: {wrong_checks(p['before']) or 'the test finds nothing'}"[:500], flush=True)
    return bad


def hash_of(files):
    import hashlib
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only run the programs through the test, no model")
    ap.add_argument("--report", action="store_true", help="only the table")
    ap.add_argument("--jobs", type=int, default=3, help="reviews at the same time")
    ap.add_argument("--context", type=int, default=60000, help="tokens that one chat may hold before it has to end")
    ap.add_argument("--limit", type=int, help="only the first programs, for a short look")
    ap.add_argument("--role", default="coder", help="section of config.json")
    args = ap.parse_args()
    if args.report:
        return print(report(saved_runs()))
    mode, note = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))              # nobody can read the answers
    print(f"[sandbox] {note}")
    if mode != "bwrap":
        raise SystemExit("This exam runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    programs = items()[:args.limit]
    who = info = model = None
    if not args.check:
        from llm import load_config
        from step5_agent import code_version
        from step6_ideas import make_model
        model = make_model(load_config(), args.role)
        info = model.server_info()
        if "error" in info:
            raise SystemExit("No model answers. Start one first.")
        who = re.sub(r"(-\d+-of-\d+)?\.gguf$", "", os.path.basename(str(info.get("model_path"))))
        if not (info.get("modalities") or {}).get("vision"):
            raise SystemExit(f"{who} runs without its picture file, so it cannot see the pictures. For Muse: see servers/pc/start_glimmer.sh")
    print(f"First plain code tests the {len(programs)} programs (a few minutes, only once) ...", flush=True)
    bad = before(programs, mode)
    if args.check:
        print(f"{bad} programs are not as expected. Send me this output, please." if bad else "All as expected: the right ones are right, the others are wrong.")
        sys.exit(1 if bad else 0)
    programs = [p for p in programs if p["before"]["solved"] == (p["kind"] == "right")]
    from tools.export_runs import clean
    with open(os.path.join(AGENTS, "prompts", "code_reviewer_v1.md"), encoding="utf-8") as f:
        system = f.read()
    base, version = os.path.join(RUNS, who), code_version()

    def load(p):
        path = os.path.join(base, p["id"], "record.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def save(p, record):
        path = os.path.join(base, p["id"], "record.json")
        with open(path + ".new", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1, ensure_ascii=False)
        os.replace(path + ".new", path)

    def review(p):
        folder = os.path.join(base, p["id"])
        work = os.path.join(folder, "work")
        exam.fill(work, p["task"], p["k"])
        for name, text in p["files"].items():
            with open(os.path.join(work, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
        started = time.time()
        shop = Workshop(work, mode, timeout=exam.LIMIT, ram_gb=2, threads=exam.THREADS, finish=FINISH)
        r = build(model, system, question(p), shop, os.path.join(folder, "transcript.md"), max_context=args.context)
        said = r["said"]
        r["verdict"] = "wrong" if "wrong" in str(said.get("verdict", "")).lower() else "right" if "right" in str(said.get("verdict", "")).lower() else "none"
        files = exam.source_files(work, p["task"], p["lang"])
        save(p, {**{k: p[k] for k in ("id", "kind", "writer", "name", "task", "lang", "k", "what", "before")}, "started": round(started, 1), "date": dt.date.today().isoformat(),
                 "max_context": args.context, **r, "changed": sorted(n for n in {*files, *p["files"]} if files.get(n) != p["files"].get(n)), "files": files,
                 "server": {k: info.get(k) for k in ("build_info", "n_ctx", "total_slots")}, "code_version": version})
        return p, r

    todo = [p for p in programs if load(p) is None]
    print(f"[model] {who}: {len(programs)} programs to check, {len(programs) - len(todo)} are done already", flush=True)
    pool = ThreadPoolExecutor(args.jobs)
    try:
        for n, f in enumerate(as_completed([pool.submit(review, p) for p in todo]), 1):
            p, r = f.result()
            print(f"[{n}/{len(todo)}] {p['id']} {p['name'].rsplit('_', 1)[0]}: says {r['verdict']}, {r['seconds'] / 60:.1f} min, {r['tokens']:,} tokens, {r['steps']} tool calls"
                  + ("" if r["end"] == "finish" else f", stopped by the {r['end']}"), flush=True)
    except (KeyboardInterrupt, RuntimeError) as e:
        sandbox.stop_all()
        print(f"\n{'Stopped.' if isinstance(e, KeyboardInterrupt) else 'The server does not answer: ' + str(e)[:300]}\nThe same line goes on with the programs that are missing.", flush=True)
        os._exit(1)                                       # the other chats do not wait for their answers
    pool.shutdown()

    print("\nNow plain code tests every program again, one after the other.", flush=True)
    out = os.path.join(RESULTS, f"review_v1_{who}")
    os.makedirs(os.path.join(out, "reviews"), exist_ok=True)
    rows = []
    for p in sorted(programs, key=lambda p: (p["kind"], p["writer"], p["name"])):
        r = load(p)
        if "after" not in r:
            r["after"] = p["before"] if not r["changed"] else exam.test(r["files"], os.path.join(base, p["id"], "test"), p["task"], p["lang"], p["k"], mode)
            save(p, r)
        ok = r["after"]["solved"]
        print(f"{p['kind']:6s} {p['writer']} {p['name']}: said {r['verdict']}, now {'right' if ok else 'wrong'}" + (f". Hidden: {p['what']}" if p["kind"] == "hidden" and not ok else ""), flush=True)
        # what the reviewer did, only where something went wrong. The programs themselves are in the results of the code exam
        if (p["kind"] == "right") == (r["verdict"] == "wrong") or not ok:
            with open(os.path.join(base, p["id"], "transcript.md"), encoding="utf-8") as f, \
                    open(os.path.join(out, "reviews", f"{p['kind']}_{p['writer']}_{p['name']}.md"), "w", encoding="utf-8", newline="\n") as g:
                g.write(clean(f.read()))
        rows.append({k: v for k, v in r.items() if k != "files"})
    with open(os.path.join(out, "reviews.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(clean(json.dumps(r, ensure_ascii=False)) + "\n" for r in rows)
    text = report(saved_runs())
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"\n{text}\nSave it: git add results && git commit -m 'Review exam: {who}' && git pull --rebase && git push")


if __name__ == "__main__":
    main()
