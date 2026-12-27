"""Two languages: Muse solves a task twice, in two languages and two chats, and plain code compares the numbers.

  1  Muse reads the task and names the numbers that will be compared (spec.json, you can change it and start again)
  2  two programs, by default in C++ and Python, without seeing each other
  3  plain code runs both in an empty folder. The same numbers: done
  4  different: a third program, again in the first language. Two of three agree: done
  5  still different: Muse checks a program and is told which numbers differ, at most two new chats. But if a program was too slow, a new one is
     written instead: in the exam of Dec 27 seven looks could not save a program with a slow method, and none of them changed it
  6  still different: it says so, with a table of all numbers. This is where Qwen or you come in

  bash pair.sh examples/precision.md                        # starts Muse, solves the task, stops Muse
  bash pair.sh my_task.md data.csv --languages julia r      # with a file, in other languages
The same line goes on where it stopped. Everything is in runs/pairs/<task>/, the answer in result.md there. Every comparison also gets a line in
runs/pairs/log.jsonl: which language was the odd one. bash pair.sh --log shows them. runs/ is not in git, so a private task stays private.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext

import sandbox
from builder import Workshop, _tool, build

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs", "pairs")
LANGUAGES = {                                                  # name, its files, what the builder has to know
    "cpp": ("C++", (".cpp",), "Compile with g++ -O2 -std=c++17, and -fopenmp if you need threads. Leave out -ffast-math, it changes results. Shell scripts only start it."),
    "python": ("Python", (".py",), "NumPy is there. Do not call a program in another language."),
    "r": ("R", (".R", ".r"), "Start it with Rscript. Do not write C++ code in it."),
    "julia": ("Julia", (".jl",), "JULIA_NUM_THREADS is set, so start it without -t. Results inside functions, not at the top of the file."),
}
SOURCES = (".sh", ".cpp", ".h", ".hpp", ".py", ".R", ".r", ".jl")
STEPS, LIMIT, RAM, THREADS, LOOKS = 80, 300, 4, 4, 2
TOO_SLOW = (f"\n\nAn earlier program for this task was stopped after {LIMIT} seconds: its method was too slow. Before you write yours, work out how many steps your method needs, "
            "and choose one that is done in a quarter of the time.")
FINISH = _tool("finish", "End the review. Call it when you have checked everything and repaired what was wrong.",
               verdict='"right" if his files did exactly what the task says before you changed anything, otherwise "wrong"', mistakes='every mistake that you found and what you changed, or "none"')


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".new", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(path + ".new", path)


# the numbers ---------------------------------------------------------------------------------
def right_spec(spec):
    """The spec if it can be used, otherwise ValueError."""
    results = spec["results"]
    names = [r["name"] for r in results]
    if not 1 <= len(names) <= 20 or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("the results need 1 to 20 different names")
    for r in results:
        r["tolerance"] = float(r.get("tolerance", 0))
        if not 0 <= r["tolerance"] <= 0.1:
            raise ValueError(f"the tolerance of {r['name']} must lie between 0 and 0.1")
    return {"decided": [str(d) for d in spec.get("decided", [])], "results": results}


def plan(model, task):
    """Muse names the numbers."""
    why = ""
    for _ in range(3):
        answer = model.chat(read(os.path.join(HERE, "prompts", "pair_results_v2.md")), task + why, max_tokens=16384)["answer"]
        try:
            return right_spec(json.loads(answer[answer.index("{"):answer.rindex("}") + 1]))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            why = f"\n\n(An earlier answer could not be used: {e}. Send only the JSON object.)"
    raise SystemExit("Muse did not name numbers that can be compared. Does the task ask for numbers at all?")


def digits(x):
    """How many digits a long number has that is kept as text (more than 17, a float cannot hold them), otherwise 0."""
    m = re.fullmatch(r"-?0*\.?0*(\d*\.?\d*)([eE][-+]?\d+)?", x) if isinstance(x, str) else None
    n = len(m[1].replace(".", "")) if m else 0
    return n if n > 17 else 0


def number(text):
    """A number of results.json: a float, or the text itself if a float would lose digits."""
    return text if digits(text) else float(text)


def same(a, b, tolerance):
    n, m = digits(a), digits(b)
    if n and m:                                                # both are long: compare as far as the shorter one goes
        with localcontext() as c:
            c.prec = max(n, m) + 10
            x, y = Decimal(a), Decimal(b)
            return abs(x - y) <= max(Decimal(tolerance), Decimal(10) ** (1 - min(n, m))) * max(abs(x), abs(y))
    if n or m:                                                 # one program has printed only a normal number
        a, b = float(a) if n else a, float(b) if m else b
        tolerance = max(tolerance, 1e-15)
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(same(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return type(a) is type(b) and a == b
    if isinstance(a, int) and isinstance(b, int) and tolerance == 0:
        return a == b
    return math.isfinite(a) and math.isfinite(b) and (a == b or math.isclose(a, b, rel_tol=tolerance, abs_tol=min(1e-12, tolerance / 1000)))


def different(a, b, spec):
    """The names of the results in which two programs differ. None if one of them has no complete results."""
    if a is None or b is None:
        return None
    return [r["name"] for r in spec["results"] if not same(a[r["name"]], b[r["name"]], r["tolerance"])]


def partners(v, others, spec):
    return [o for o in others if o is not v and different(v["numbers"], o["numbers"], spec) == []]


# the programs --------------------------------------------------------------------------------
def fresh(folder, inputs, files=None):
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    for path in inputs:
        shutil.copy(path, folder)
    for name, text in (files or {}).items():
        write(os.path.join(folder, name), text)


def sources(folder, inputs):
    """The program files that lie in a folder. Links and the input files do not count."""
    given = {os.path.basename(p) for p in inputs}
    out = {}
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name.endswith(SOURCES) and name not in given and os.path.isfile(path) and not os.path.islink(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                out[name] = f.read()
    return out


def test(files, lang, folder, inputs, spec, mode):
    """Runs a program in an empty folder: {numbers or None, trouble, program_seconds}."""
    fresh(folder, inputs, files)
    if "run.sh" not in files or not any(n.endswith(LANGUAGES[lang][1]) for n in files):
        return {"numbers": None, "trouble": f"run.sh or the {LANGUAGES[lang][0]} program is missing", "program_seconds": None}
    rc, _, err, info = Workshop(folder, mode, timeout=LIMIT, ram_gb=RAM, threads=THREADS).command("bash run.sh")
    out = {"numbers": None, "trouble": "", "slow": rc is None, "program_seconds": info["seconds"]}
    path = os.path.join(folder, "results.json")
    if rc != 0:
        out["trouble"] = f"run.sh {'ended with exit code ' + str(rc) if rc is not None else 'was stopped'}: {err.strip()[-300:]}"
    elif not os.path.isfile(path) or os.path.islink(path):
        out["trouble"] = "there is no results.json"
    else:
        try:
            got = json.loads(read(path), parse_float=number)
            missing = [r["name"] for r in spec["results"] if r["name"] not in got]
            if missing:
                out["trouble"] = f"results.json has no {', '.join(missing)}"
            else:
                out["numbers"] = {r["name"]: got[r["name"]] for r in spec["results"]}
        except (ValueError, TypeError) as e:
            out["trouble"] = f"results.json cannot be read: {e}"
    return out


class Job:
    """One task with its folder."""

    def __init__(self, model, task, inputs, languages, folder, mode, context):
        self.model, self.task, self.inputs, self.languages, self.folder, self.mode, self.context = model, task, inputs, languages, folder, mode, context
        spec = os.path.join(folder, "spec.json")
        if not os.path.exists(spec):
            print("Muse names the numbers that will be compared ...", flush=True)
            write(spec, json.dumps(plan(model, task), indent=2, ensure_ascii=False) + "\n")
        try:
            self.spec = right_spec(json.loads(read(spec)))
        except (ValueError, KeyError, TypeError) as e:
            raise SystemExit(f"{spec} cannot be used: {e}")
        self.mark = hashlib.sha256(json.dumps(self.spec, sort_keys=True).encode()).hexdigest()[:8]      # programs for an older spec do not count
        files = f"\n\nInput files, already in the folder: {', '.join(os.path.basename(p) for p in inputs)}" if inputs else ""
        self.full = (task.rstrip() + files + "".join(["\n\nDecided for both programs:\n" + "\n".join(f"- {d}" for d in self.spec["decided"])] if self.spec["decided"] else [])
                     + "\n\nresults.json has exactly these results:\n" + "\n".join(f"- {r['name']}: {r.get('meaning', '')}" + (f" Small example: {r['example']}" if r.get("example") else "") for r in self.spec["results"])
                     + ("\nIf an example and the task do not agree, the task is right." if any(r.get("example") for r in self.spec["results"]) else ""))
        print("Compared: " + ", ".join(r["name"] for r in self.spec["results"]), flush=True)
        for r in self.spec["results"]:
            if r.get("example"):
                print(f"  {r['name']}, example of Muse: {r['example']}", flush=True)

    def version(self, name, lang, work):
        """One program, from its record or new. work(folder) lets the model work and returns its record."""
        place = os.path.join(self.folder, name)
        record = os.path.join(place, "record.json")
        if os.path.exists(record):
            r = json.loads(read(record))
            if r["spec"] == self.mark and r["lang"] == lang:
                print(f"{name}: is there already", flush=True)
                return r
        print(f"{name}: Muse works ...", flush=True)
        os.makedirs(place, exist_ok=True)
        r = work(os.path.join(place, "work"), os.path.join(place, "transcript.md"))
        files = sources(os.path.join(place, "work"), self.inputs)
        r = {"name": name, "lang": lang, "spec": self.mark, "date": dt.date.today().isoformat(), **r, "files": files, **test(files, lang, os.path.join(place, "test"), self.inputs, self.spec, self.mode)}
        write(record, json.dumps(r, ensure_ascii=False))
        print(f"{name}: {r['seconds'] / 60:.1f} min, {r['tokens']:,} tokens. " + (r["trouble"] or json.dumps(r["numbers"], ensure_ascii=False)[:300]), flush=True)
        return r

    def write_program(self, k, lang, slow=False):
        language, _, note = LANGUAGES[lang]
        system = read(os.path.join(HERE, "prompts", "pair_builder_v1.md")).replace("{language}", language).replace("{note}", note)

        def work(folder, transcript):
            fresh(folder, self.inputs)
            return build(self.model, system, self.full + (TOO_SLOW if slow else ""), Workshop(folder, self.mode, timeout=LIMIT, ram_gb=RAM, threads=THREADS), transcript, max_steps=STEPS, max_context=self.context)
        return self.version(f"{k}_{lang}", lang, work)

    def check_program(self, k, v, others):
        """A new chat checks a program. It hears what the comparison says, but not who is right."""
        rows = "\n".join(f"- program {n} ({LANGUAGES[o['lang']][0]}): {json.dumps(o['numbers'], ensure_ascii=False) if o['numbers'] else 'no result, ' + o['trouble']}" for n, o in enumerate(others, 2))
        mine = json.dumps(v["numbers"], ensure_ascii=False) if v["numbers"] else "no result, " + v["trouble"]
        files = "\n\n".join(f"## {n}\n\n````\n{t.rstrip()}\n````" for n, t in v["files"].items()) or "No program files."
        question = (f"# The task that he got\n\n{self.full}\n\nIt has to be written in {LANGUAGES[v['lang']][0]}, and \"bash run.sh\" has to do everything.\n\n# The files that he has handed in\n\n{files}\n\n"
                    f"# What a comparison says\n\nNo two programs for this task agree. Nobody knows who is right.\n- his program: {mine}\n{rows}\nThe numbers that differ show where to look. Work it out yourself, and never write a number of another program into his.")

        def work(folder, transcript):
            fresh(folder, self.inputs, v["files"])
            return build(self.model, read(os.path.join(HERE, "prompts", "code_reviewer_v2.md")), question, Workshop(folder, self.mode, timeout=LIMIT, ram_gb=RAM, threads=THREADS, finish=FINISH),
                         transcript, max_steps=STEPS, max_context=self.context)
        return self.version(f"check{k}_{v['lang']}", v["lang"], work)

    def go(self):
        """(how it ended, the program that counts or None, all versions)"""
        a, b = self.languages
        with ThreadPoolExecutor(2) as pool:
            versions = list(pool.map(lambda x: self.write_program(*x), ((1, a), (2, b))))
        if partners(versions[0], versions, self.spec):
            return "both agree", versions[0], versions
        print("They differ. A third program decides.", flush=True)
        versions.append(self.write_program(3, a))
        for v in versions:
            if partners(v, versions, self.spec):
                return "two of three agree", v, versions
        written = list(versions)                               # without the checked ones: they have seen the numbers of the others
        for k in range(1, LOOKS + 1):
            slow = next((v for v in written if v.get("slow")), None)
            if slow:
                print(f"No two agree, and {slow['name']} was too slow. Muse writes a new program.", flush=True)
                written.append(self.write_program(3 + k, a, slow=True))
                versions.append(written[-1])
                if partners(written[-1], written, self.spec):
                    return "agrees with a new program", written[-1], versions
                continue
            # with two results or more one of them is checked, otherwise a program that has none: it can then agree with the other one
            some = [v for v in written if v["numbers"]]
            first = some[0] if len(some) > 1 else next(v for v in written if not v["numbers"])
            others = [v for v in written if v is not first]
            print(f"No two agree. Muse checks {first['name']}, look {k} of {LOOKS}.", flush=True)
            versions.append(self.check_program(k, first, others))
            if partners(versions[-1], others, self.spec):
                return "agrees after a check", versions[-1], versions
        return "open", None, versions


def odd_ones(v, versions, spec):
    """The first programs whose numbers differ from those that count, with the names of the results."""
    return [{"name": o["name"], "lang": o["lang"], "different": different(v["numbers"], o["numbers"], spec), "trouble": o["trouble"]} for o in versions
            if not o["name"].startswith("check") and different(v["numbers"], o["numbers"], spec) != []] if v else []


def result(job, end, v, versions):
    say = {"both agree": "Both languages give the same numbers.", "two of three agree": "Two of three programs agree.",
           "agrees with a new program": "One program was too slow. A new one agrees with another one, and nobody has seen the numbers of the others.",
           "agrees after a check": "The programs differed. After a check two agree. This is weaker than an agreement without a check: the checker knew the other numbers.",
           "open": "**No two programs agree. Do not use these numbers.** Next: Qwen, or a look at the task: does it leave something open?"}[end]
    L = [f"# {end[0].upper() + end[1:]}", "", say, "", "| Result | " + " | ".join(o["name"] for o in versions) + " |", "|---|" + "---|" * len(versions)]
    L += [f"| {r['name']} | " + " | ".join(json.dumps(o["numbers"][r["name"]], ensure_ascii=False).replace("|", "/")[:60] if o["numbers"] else "none" for o in versions) + " |" for r in job.spec["results"]]
    L += ["| **Minutes of Muse** | " + " | ".join(f"{o['seconds'] / 60:.1f}" for o in versions) + " |", "| **The program runs, seconds** | " + " | ".join(str(o["program_seconds"]) for o in versions) + " |"]
    L += [""] + [f"- {o['name']} is the odd one: {o['trouble'] or 'different in ' + ', '.join(o['different'] or [])}" for o in odd_ones(v, versions, job.spec)]
    L += [f"- Decided by Muse, not by the task: {d}" for d in job.spec["decided"]]
    L += [f"- Example of Muse for {r['name']}, is it what you mean? {r['example']}" for r in job.spec["results"] if r.get("example")]
    if v:
        L += ["", f"The program to use is in `{v['name']}/test/`. Start it with `bash run.sh`."]
    return "\n".join(L) + "\n"


def show_log():
    path = os.path.join(RUNS, "log.jsonl")
    rows = {r["folder"]: r for r in map(json.loads, read(path).splitlines())} if os.path.exists(path) else {}
    print(f"{len(rows)} tasks. " + ", ".join(f"{end}: {sum(r['end'] == end for r in rows.values())}" for end in ("both agree", "two of three agree", "agrees with a new program", "agrees after a check", "open")))
    for r in rows.values():
        if r["end"] != "both agree":
            print(f"- {r['folder']} ({r['date']}), {r['end']}. " + "; ".join(f"odd: {o['name']}, {o['trouble'] or ', '.join(o['different'] or [])}" for o in r["odd"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task", nargs="?", help="a text file with the task")
    ap.add_argument("files", nargs="*", help="input files")
    ap.add_argument("--languages", nargs=2, choices=list(LANGUAGES), default=["cpp", "python"])
    ap.add_argument("--context", type=int, default=85000)
    ap.add_argument("--role", default="coder", help="section of config.json")
    ap.add_argument("--log", action="store_true", help="only show where languages disagreed")
    args = ap.parse_args()
    if args.log:
        return show_log()
    if not args.task or not all(os.path.isfile(p) for p in (args.task, *args.files)):
        raise SystemExit("Name a file with the task, and input files if there are any: bash pair.sh examples/precision.md")
    names = [os.path.basename(p) for p in args.files]
    if len(set(names)) != len(names) or {"run.sh", "results.json"} & set(names):
        raise SystemExit("The input files need different names, and none may be called run.sh or results.json.")
    task = read(args.task)
    h = hashlib.sha256(json.dumps([task, args.languages]).encode())
    for p in args.files:
        with open(p, "rb") as f:
            h.update(os.path.basename(p).encode() + f.read())
    folder = os.path.join(RUNS, re.sub(r"\W+", "_", os.path.splitext(os.path.basename(args.task))[0]) + "_" + h.hexdigest()[:6])
    mode, note = sandbox.resolve_mode("auto", hide=(HERE,))
    print(f"[sandbox] {note}")
    if mode != "bwrap":
        raise SystemExit("This runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    from llm import load_config
    from step6_ideas import make_model
    model = make_model(load_config(), args.role)
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers. Start it with bash pair.sh, or start one first.")
    start = time.time()
    try:
        write(os.path.join(folder, "task.md"), task)
        job = Job(model, task, args.files, args.languages, folder, mode, args.context)
        end, v, versions = job.go()
    except (KeyboardInterrupt, RuntimeError) as x:
        sandbox.stop_all()
        print(f"\n{'Stopped.' if isinstance(x, KeyboardInterrupt) else 'The server does not answer: ' + str(x)[:300]}\nThe same line goes on with what is missing.", flush=True)
        os._exit(1)
    text = result(job, end, v, versions)
    write(os.path.join(folder, "result.md"), text)
    row = {"folder": os.path.basename(folder), "date": dt.date.today().isoformat(), "model": os.path.basename(str(info.get("model_path"))), "build": info.get("build_info"), "end": end, "languages": args.languages,
           "counts": v and v["name"], "odd": odd_ones(v, versions, job.spec), "tokens": sum(o["tokens"] for o in versions), "minutes": round((time.time() - start) / 60, 1)}
    with open(os.path.join(RUNS, "log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n{text}\nAll of it: {os.path.relpath(folder, HERE)}")


if __name__ == "__main__":
    main()
