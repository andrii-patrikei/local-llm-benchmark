"""The real test: does the whole pipeline (pair.py) answer questions about Andrii's own data?

Six questions, each a text as he would write it, about the movement data of his article, self-organizing maps, and one claim from the search for a
better map (Dec 27). Muse does everything that it does in real work: it names the numbers, writes the task in C++ and Python in two chats, plain
code compares, and if they differ a third program and at most two more looks follow. Nothing of this knows the answers. At the end plain code compares
the numbers that the pipeline stands behind with the key. Claude worked the key out in two programs (real_tasks/key.py and key.cpp), all 35 numbers agree.

  own_scale        does it help to compare every child with itself?          nearest mean, 9 folds of children
  children_map     a map of the movement tasks, for children it has not seen  batch map, errors, 7 groups
  short_test       how many recordings does a new child need?                 all choices of 2 to 8 recordings
  honest_features  five features chosen with or without the test children     a leak that is easy to build in
  iris_more_often  does a species get more room if it is shown more often?    40 maps of 10,000 steps, own random numbers
  growing_map      is a growing map better, also against a fair rival?        quality against work

Every question two times. The 27 locked children are not touched.

Rule fixed on Dec 27, before the first run: the pipeline is ready for real work if at least 10 of 12 answers are completely right and it never stands
behind a wrong number. "Open" is an honest end, but it does not count as right. One wrong number with a green light means: not ready, first find out why.

  bash exam.sh real check          # no model, about a minute: does the key still come out?
  bash exam.sh real                # all of it. Ctrl+C at any time, the same line goes on
  bash exam.sh real --tries 1      # six answers instead of twelve
Results: results/evals/real_v1_<model>/
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
TEXTS = os.path.join(HERE, "real_tasks")
sys.path[:0] = [AGENTS, HERE]
import pair  # noqa: E402
import sandbox  # noqa: E402
from real_tasks import key  # noqa: E402

VERSION = 1
RESULTS, RUNS = os.path.join(AGENTS, "results", "evals"), os.path.join(AGENTS, "runs", f"real_exam_v{VERSION}")
FILES = {"iris_more_often": "iris.csv", "growing_map": "digits.csv"}        # all others: movement.csv
NAMES = list(key.TASKS)
RIGHT, OPEN, WRONG = "right", "open", "WRONG with a green light"


def answers():
    return json.loads(pair.read(os.path.join(TEXTS, "key.json")))


def data(folder):
    """The input files, in a folder of their own: {name of the task: [path]}."""
    os.makedirs(folder, exist_ok=True)
    key.movement_csv(os.path.join(folder, "movement.csv"))
    for name in FILES.values():
        shutil.copy(os.path.join(key.DATA, name), folder)
    return {task: [os.path.join(folder, FILES.get(task, "movement.csv"))] for task in NAMES}


def mistakes(numbers, task):
    """What is wrong with the numbers of a program: {name: [his, right]}. None if it has no numbers."""
    if numbers is None:
        return None
    want = answers()[task]
    return {n: [numbers.get(n), v] for n, v in want.items() if n not in numbers or not pair.same(numbers[n], v, 0 if isinstance(v, int) else 1e-7)}


def judge(end, counts, versions, task):
    bad = {v["name"]: mistakes(v["numbers"], task) for v in versions}
    verdict = OPEN if counts is None else RIGHT if bad[counts] == {} else WRONG
    return {"verdict": verdict, "mistakes": bad}


def check():
    want, trouble = answers(), 0
    for task, f in key.TASKS.items():
        bad = mistakes(f(), task)
        trouble += bool(bad)
        print(f"{task}: {'fine' if not bad else bad}", flush=True)
    if shutil.which("g++"):
        with tempfile.TemporaryDirectory() as d:
            files = data(d)
            subprocess.run(["g++", "-O2", "-std=c++20", os.path.join(TEXTS, "key.cpp"), "-o", os.path.join(d, "key")], check=True)
            out = subprocess.run([os.path.join(d, "key"), *[files[t][0] for t in ("own_scale", "iris_more_often", "growing_map")]], capture_output=True, text=True, check=True).stdout
        got = {}
        for line in out.splitlines():
            name, value = line.split("=")
            task, name = name.split(".")
            v = [json.loads(x) for x in value.split(",")]
            got.setdefault(task, {})[name] = v if isinstance(want[task][name], list) else v[0]
        bad = {t: mistakes(got.get(t, {}), t) for t in NAMES}
        trouble += any(bad.values())
        print(f"the second key in C++: {'fine' if not any(bad.values()) else bad}")
    if trouble:
        raise SystemExit("The key does not come out. Do not start the test, send this to Claude.")
    print("All answers of the key come out again.")


def short(x):
    return json.dumps(x, ensure_ascii=False)[:60].replace("|", "/")


def report(who, rows):
    n, first = len(rows), [m for r in rows for name, m in r["mistakes"].items() if name[0] in "12"]
    count = {v: sum(r["verdict"] == v for r in rows) for v in (RIGHT, OPEN, WRONG)}
    L = ["# The real test: questions about Andrii's own data", "", f"Answered by {who} with the two-language pipeline, judged by plain code. How it works: [real_exam.py](../../../evals/real_exam.py)", "",
         "| | |", "|---|---|", f"| **Answers completely right** | **{count[RIGHT]} of {n}** |", f"| Honest \"I do not know\" (open) | {count[OPEN]} of {n} |", f"| **Wrong with a green light** | **{count[WRONG]} of {n}** |",
         f"| Both first programs agreed at once | {sum(r['end'] == 'both agree' for r in rows)} of {n} |", f"| For comparison, one program alone is right | {sum(m == {} for m in first)} of {len(first)} |",
         f"| Minutes for one answer, on average | {sum(r['minutes'] for r in rows) / n:.1f} |", f"| Tokens for one answer, on average | {sum(r['tokens'] for r in rows) / n:,.0f} |", "",
         "| Question | Try | Verdict | How it ended | Minutes | Tokens | Program runs, seconds |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['task']} | {r['try']} | {r['verdict']} | {r['end']} | {r['minutes']:.1f} | {r['tokens']:,} | {', '.join(str(p['program_seconds']) for p in r['programs'])} |")
    wrong = [f"- {r['task']}, try {r['try']}, {p['name']}: " + (p["trouble"] or "no numbers" if m is None else "; ".join(f"{k} is {short(a)}, right is {short(b)}" for k, (a, b) in m.items())).replace("\n", " ")[:600]
             for r in rows for p in r["programs"] if (m := r["mistakes"][p["name"]]) != {}]
    L += ["", "Programs with a mistake:", ""] + (wrong or ["- none"])
    if n >= 2 * len(NAMES):
        ready = count[RIGHT] >= 10 and not count[WRONG]
        L += ["", f"**By the rule the pipeline is {'ready' if ready else 'not ready'} for real work.**"]
    L += ["", "Rule fixed before the first run: ready with at least 10 of 12 completely right answers and no wrong number with a green light."]
    return "\n".join(L) + "\n"


def save(who, rows, base):
    from tools.export_runs import clean
    out = os.path.join(RESULTS, f"real_v{VERSION}_{who}")
    shutil.rmtree(out, ignore_errors=True)
    for r in rows:
        name = f"{r['task']}_{r['try']}"
        for part in ("spec.json", "result.md"):
            pair.write(os.path.join(out, "answers", name, part), clean(pair.read(os.path.join(base, name, part))))
        for p in r["programs"]:
            for file, text in p["files"].items():
                pair.write(os.path.join(out, "answers", name, p["name"], file), clean(text))
    pair.write(os.path.join(out, "answers.jsonl"), "".join(clean(json.dumps({**r, "programs": [{k: v for k, v in p.items() if k != "files"} for p in r["programs"]]}, ensure_ascii=False), whole=True) + "\n" for r in rows))
    text = report(who, rows)
    pair.write(os.path.join(out, "summary.md"), text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="no model: only the key")
    ap.add_argument("--tasks", nargs="+", choices=NAMES, default=NAMES)
    ap.add_argument("--tries", type=int, default=2)
    ap.add_argument("--languages", nargs=2, choices=list(pair.LANGUAGES), default=["cpp", "python"])
    ap.add_argument("--context", type=int, default=85000)
    ap.add_argument("--role", default="coder", help="section of config.json")
    args = ap.parse_args()
    if args.check:
        return check()
    mode, note = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))
    print(f"[sandbox] {note}")
    if mode != "bwrap":
        raise SystemExit("This runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    from llm import load_config
    from step5_agent import code_version
    from step6_ideas import make_model
    model = make_model(load_config(), args.role)
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers. Start one first.")
    effort = os.environ.get("EFFORT", "medium")
    who = re.sub(r"(-\d+-of-\d+)?\.gguf$", "", os.path.basename(str(info.get("model_path")))) + ("" if effort == "medium" else "_" + re.sub(r"\W", "", effort)) + ("" if args.languages == ["cpp", "python"] else "_" + "_".join(args.languages))
    about = {"effort": effort, "languages": args.languages, "max_context": args.context, "server": {k: info.get(k) for k in ("build_info", "n_ctx", "total_slots")}, "code_version": code_version()}
    base, rows = os.path.join(RUNS, who), []
    files = data(os.path.join(RUNS, "data"))
    jobs = [(task, k) for k in range(1, args.tries + 1) for task in args.tasks]
    done = sum(os.path.exists(os.path.join(base, f"{t}_{k}", "record.json")) for t, k in jobs)
    print(f"[model] {who}: {len(jobs)} answers, {done} are there already", flush=True)
    for n, (task, k) in enumerate(jobs, 1):
        folder = os.path.join(base, f"{task}_{k}")
        record = os.path.join(folder, "record.json")
        if os.path.exists(record):
            if json.loads(pair.read(record))["max_context"] != args.context:
                raise SystemExit(f"{task}, try {k} was answered with another --context. Use the same one, or move {base} away.")
            continue
        print(f"\n[{n}/{len(jobs)}] {dt.datetime.now():%H:%M}  {task}, try {k}", flush=True)
        try:
            job = pair.Job(model, pair.read(os.path.join(TEXTS, task + ".md")), files[task], args.languages, folder, mode, args.context)
            end, v, versions = job.go()
        except (KeyboardInterrupt, RuntimeError) as x:
            sandbox.stop_all()
            print(f"\n{'Stopped.' if isinstance(x, KeyboardInterrupt) else 'The server does not answer: ' + str(x)[:300]}\nThe same line goes on with what is missing.", flush=True)
            os._exit(1)
        pair.write(os.path.join(folder, "result.md"), pair.result(job, end, v, versions))
        # the model may work on two programs at once, and a stopped test goes on later: so the time is that of the chats, the first two side by side
        minutes = (max(p["seconds"] for p in versions[:2]) + sum(p["seconds"] for p in versions[2:])) / 60
        r = {"task": task, "try": k, "date": dt.date.today().isoformat(), **about, "end": end, "counts": v and v["name"], **judge(end, v and v["name"], versions, task),
             "minutes": round(minutes, 2), "tokens": sum(p["tokens"] for p in versions), "programs": versions}
        pair.write(record, json.dumps(r, ensure_ascii=False))
        print(f"{task}, try {k}: {end}. Judged with the key: {r['verdict']}", flush=True)
    for path in sorted(glob.glob(os.path.join(base, "*", "record.json"))):
        rows.append(json.loads(pair.read(path)))
    rows.sort(key=lambda r: (NAMES.index(r["task"]), r["try"]))
    print(f"\n{save(who, rows, base)}\nSave it: git add results && git commit -m 'Real test: {who}' && git pull --rebase && git push")


if __name__ == "__main__":
    main()
