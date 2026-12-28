"""What helps the builder: a longer text, a library, or both?

The builder gets a short text today (prompts/builder_v1.md, 370 words) and no library. The first tests with Qwen had a much longer text and
could search Wikipedia, Stack Overflow and the manuals. Nobody has compared that. So one model writes the same programs in four ways:
  short            the short text, as in all exams so far
  long             prompts/builder_long_v1.md, 1030 words: the rules of the first tests (docs/INSTRUCTIONS.md, v5.2), brought up to date
  short_library    the short text, and the tool search_library: the offline copies in the "library" part of config.json, without the papers but
                   with the manuals of all languages that lie next to them. Two searches have to come before the first file
  long_library     both
Everything else is the same: tasks, limits, model, and the test by plain code. What the exam itself has written before counts as "short" if
the server and the limits are the same, so only three ways are left to do.

  python evals/help_exam.py --check             # first, no model: does the library answer, from where, and how fast?
  python evals/help_exam.py                     # the model on port 8081 writes what is missing, then the table
  python evals/help_exam.py --ways long         # only some of the ways
  python evals/help_exam.py --exam code         # the tasks of code_exam.py. Muse has almost all of them right, so there is nothing to gain
  python evals/help_exam.py --report            # only the table

First only the library, on the easy tasks and then on the hard ones (Andrii, Dec 24). exam.sh starts the model and stops it again:
  bash exam.sh libs check        # no model: does the library answer?
  bash exam.sh libs easy         # the code exam: 24 programs without the library and 24 with it
  bash exam.sh libs hard         # the four hard tasks in which Muse made mistakes, four tries each: 32 programs without and 32 with the library
Both runs give Muse 80 tool calls and 85,000 tokens for each chat. In the hard exam it had 40 and 60,000, and 4 of its 6 wrong programs had simply
used up the 40 calls. All programs are new, the ones "without" too, so the tasks were not picked and judged with the same tries.
  EXAM=evals/help_exam.py bash exam.sh muse         # all four ways with the hard tasks
  EFFORT=high bash exam.sh libs hard --ways short   # Muse thinks longer: the same 32 hard programs without a library, in a folder of their own.
                                                    # Rule fixed on Dec 27, before the first run: high replaces medium only with at least 31 of 32
                                                    # right programs (medium had 27). All other runs of Muse were on medium
  EFFORT=xhigh MUSE_CTX=360448 MUSE_CHAT=120000 EXAM=evals/help_exam.py bash exam.sh muse --exam hard --ways short --steps 120 --tasks deepzoom islands centres doubling --tries 4
                                                    # Results of Dec 27: medium 27, high 30, xhigh with this larger room 31 of 32. Without EFFORT=xhigh:
                                                    # medium with the same room. Rule fixed before that run: with 30 or more medium stays, it needs a
                                                    # third of the time. With fewer xhigh takes over the hard tasks
Ctrl+C ends it, the same line goes on where it stopped. Results: results/evals/help_v2_<exam>_<model>/

With all four ways both questions are answered with all programs: 64 with the long text against 64 with the short one, half of each with the
library, and the same way round for the library. "Luck" is the chance that a help without any effect shows such a gain or a larger one (exact
test, only programs of the same task and language are compared). A real gain of 10 of 64 programs is seen in about 7 of 10 cases, smaller ones
mostly are not. With 32 against 32 a real gain of 8 programs is seen in about 3 of 4 cases, one of 4 programs only in 1 of 4.

What the trial of Dec 24 has changed (help_v1_code_..., 4 easy programs with the long text and the library): Muse was only allowed to search, and
it never did. Then "with a library" and "without" are the same thing. So since version 2 write_file waits for two searches, they come on top of
the limit of tool calls, and the exam asks: do the programs get better if the builder looks things up first?

Rule fixed on Dec 24, before the first run of version 2:
- The easy tasks can show harm, but hardly a gain: Muse has almost all of them right. The library goes on to the hard tasks if it costs at most 2
  of the 24 right programs.
- With fewer than 5 wrong programs in the short way an exam is too easy, and it says nothing about a gain.
- A help goes into the pipeline if its luck is below 5 in 100. If not, the pipeline stays as it is: short text, no library.
"""
import argparse
import collections
import datetime as dt
import glob
import json
import os
import re
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, HERE]
import sandbox  # noqa: E402
from builder import Workshop, build  # noqa: E402

VERSION, LOOK_FIRST = 2, 2                                     # a new version starts with new folders, so programs with other texts never get mixed
RESULTS, RUNS = os.path.join(AGENTS, "results", "evals"), os.path.join(AGENTS, "runs", f"help_exam_v{VERSION}")
WAYS = {"short": (False, False), "long": (True, False), "short_library": (False, True), "long_library": (True, True)}      # (long text, library)
HELPS = {"The longer text": 0, "The library": 1}
MANUALS = ("cpp", "julia", "r", "python", "numpy", "matplotlib")


# the two exams that lend their tasks ----------------------------------------------------------
class Code:
    """SOM and Mandelbrot in four languages (code_exam.py)."""
    def __init__(self):
        import code_exam as e
        self.e, self.languages, self.names, self.runs, self.steps, self.tries, self.needs_eyes = e, e.LANGUAGES, e.NAMES, e.RUNS, 30, 3, True

    def limits(self, task):
        return {"timeout": self.e.LIMIT, "ram_gb": 2, "threads": self.e.THREADS}

    def fill(self, folder, task, k):
        self.e.fill(folder, task, k)

    def files(self, folder, task, lang):
        return self.e.source_files(folder, task, lang)

    def written(self, record):
        """The files in a record of the exam itself."""
        return record["sources"]

    def test(self, files, folder, task, lang, k, mode):
        return self.e.test(files, folder, task, lang, k, mode)


class Hard(Code):
    """Eight hard tasks in C++ and Julia (hard_exam.py). One file for each program."""
    def __init__(self):
        try:
            import hard_exam as e
        except ModuleNotFoundError as error:
            if error.name != "hard_exam":
                raise
            raise SystemExit("evals/hard_exam.py is not here yet: git pull. To try this program without it: --exam code") from None
        self.e, self.languages, self.names, self.runs, self.steps, self.tries, self.needs_eyes = e, e.LANGUAGES, e.NAMES, e.RUNS, e.STEPS, e.TRIES, False

    def limits(self, task):
        return {"timeout": self.e.LIMIT, "ram_gb": self.e.RAM.get(task, 2), "threads": self.e.THREADS}

    def fill(self, folder, task, k):
        self.e.fill(folder, task)

    def files(self, folder, task, lang):
        text = self.e.source(folder, task, lang)
        return {self.e.file_name(task, lang): text} if text else {}

    def written(self, record):
        return {self.e.file_name(record["task"], record["lang"]): record["source"]} if record["source"] else {}

    def test(self, files, folder, task, lang, k, mode):
        return self.e.test(files.get(self.e.file_name(task, lang), ""), folder, task, lang, mode)


EXAMS = {"hard": Hard, "code": Code}


# the texts and the library --------------------------------------------------------------------
def instructions(way):
    text = ""
    for name, wanted in (("builder_long_v1.md", WAYS[way][0]), ("builder_v1.md", not WAYS[way][0]), ("library_v2.md", WAYS[way][1])):
        if wanted:
            with open(os.path.join(AGENTS, "prompts", name), encoding="utf-8") as f:
                text += f.read()
    return text


def with_manuals(zims):
    """The files of config.json, and the newest manual of every language that lies next to them and is not in the list."""
    there = [os.path.expanduser(z) for z in zims]
    more = []
    for name in MANUALS:
        if not any(os.path.basename(z).startswith(f"devdocs_en_{name}_") for z in there):
            found = [f for folder in sorted({os.path.dirname(z) for z in there}) for f in glob.glob(os.path.join(folder, f"devdocs_en_{name}_*.zim"))]
            more += sorted(found, key=os.path.basename)[-1:]
    return list(zims) + more


def open_library(cfg):
    """The offline copies of config.json. The papers stay out: they are about maps and brains, not about programs."""
    from rag.zim_search import library_from_config
    part = cfg.get("library") or {}
    lib = library_from_config({**cfg, "library": {**part, "papers": [], "zims": with_manuals(part.get("zims") or [])}})
    for path, why in lib.skipped:
        print(f"[library] not used: {path}: {why}")
    if not lib.sources:
        raise SystemExit("None of the files in the \"library\" part of config.json is there.")
    if lib.reranker is not None:                          # it runs on the laptop. If that is off, every search would wait for it
        lib.reranker.timeout = 20
        try:
            lib.reranker.scores("sort a list", ["How to sort a list in Python"])
        except Exception as e:
            print(f"[library] the reranker does not answer, so the passages are sorted by their words only: {str(e)[:120]}")
            lib.reranker = None
    print(f"[library] {len(lib.sources)} sources: " + ", ".join(name for name, _ in lib.sources) + f". Sorted by {'the reranker' if lib.reranker else 'words'}")
    return lib


# the table ------------------------------------------------------------------------------------
def luck(groups):
    """groups: [(programs with the help, right ones, programs without it, right ones)]. The chance that a help without any effect has at least as
    many right programs, if the right ones of every group are dealt out by chance (exact)."""
    chance, right = [1.0], 0
    for n, good, m, others in groups:
        total = good + others
        part = [comb(n, k) * comb(m, total - k) / comb(n + m, total) if total - k >= 0 else 0.0 for k in range(n + 1)]
        chance = [sum(chance[i - j] * part[j] for j in range(len(part)) if 0 <= i - j < len(chance)) for i in range(len(chance) + len(part) - 1)]
        right += good
    return min(1.0, sum(chance[right:]))


def solved(r):
    return bool(r["test"]["solved"])


def compare(rows, which):
    """(right with the help, programs, right without it, programs, luck). Only programs of the same task, language and other help are compared."""
    groups = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        way = WAYS[r["way"]]
        g, place = groups[r["task"], r["lang"], way[1 - which]], 0 if way[which] else 2
        g[place] += 1
        g[place + 1] += solved(r)
    both = [g for g in groups.values() if g[0] and g[2]]
    return tuple(sum(g[i] for g in both) for i in (1, 0, 3, 2)) + (luck(both),)


def looked_up(rows):
    """What the programs with a library have searched, as lines."""
    rows = [r for r in rows if WAYS[r["way"]][1]]
    searches = [s for r in rows for s in r["searches"]]
    if not rows:
        return []
    L = ["", "What it looked up:", "", f"- {sum(bool(r['searches']) for r in rows)} of {len(rows)} programs with a library used it, {len(searches)} searches in all, {middle([s['seconds'] for s in searches], '{:.1f}')} seconds for one "
         f"(middle of all). Sorted by {', '.join(f'{k}: {n}' for k, n in collections.Counter(s['ranking'] for s in searches).most_common()) or 'nothing'}"]
    sources = collections.Counter(f.rsplit("(", 1)[-1].rstrip(")") for s in searches for f in s["found"])
    if sources:
        L.append("- Passages came from " + ", ".join(f"{name} ({n})" for name, n in sources.most_common(6)))
    used = [r for r in rows if r["searches"]]
    if used and len(used) < len(rows):
        L.append(f"- Right: {sum(map(solved, used))} of {len(used)} programs that searched, {sum(map(solved, rows)) - sum(map(solved, used))} of {len(rows) - len(used)} that did not. This proves nothing: who searches may have the harder task")
    first = list(dict.fromkeys(r["searches"][0]["query"] for r in used))
    if first:
        L.append("- First searches: " + "; ".join(f"\"{q[:80]}\"" for q in first[:12]))
    return L


def middle(values, form="{:,.0f}"):
    values = [v for v in values if v is not None]
    return form.format(statistics.median(values)) if values else "-"


def report(who, exam, languages, names, rows, tries):
    """rows: the programs of all ways."""
    names, languages = ({k: v for k, v in d.items() if any(r[what] == k for r in rows)} for d, what in ((names, "task"), (languages, "lang")))      # only what was started
    ways = [w for w in WAYS if any(r["way"] == w for r in rows)]

    def line(name, f):
        return f"| {name} | " + " | ".join(str(f([r for r in rows if r["way"] == w])) for w in ways) + " |"

    def share(choose=lambda r: True):
        return lambda R: f"{sum(solved(r) for r in R if choose(r))} of {sum(map(choose, R))}"
    L = ["# What helps the builder: a longer text, a library, or both?", "", f"The tasks of the {exam} exam, written by {who} in up to four ways, checked by plain code. How it works: [help_exam.py](../../../evals/help_exam.py)", "",
         "| | " + " | ".join(w.replace("_", " text + ") if "_" in w else w + " text" for w in ways) + " |", "|---|" + "---|" * len(ways), line("**Right programs**", lambda R: f"**{share()(R)}**")]
    L += [line(name, share(lambda r: r["lang"] == lang)) for lang, (name, *_) in languages.items() if any(r["lang"] == lang for r in rows)]
    L += [line(name, share(lambda r: r["task"] == task)) for task, name in names.items() if any(r["task"] == task for r in rows)]
    L += [line("Minutes for one program (middle of all)", lambda R: middle([r["seconds"] / 60 for r in R], "{:.1f}")), line("Tokens for one program (middle of all)", lambda R: middle([r["tokens"] for r in R])),
          line("Tool calls for one program (middle of all)", lambda R: middle([r["steps"] for r in R])), line("Commands that failed, for each program", lambda R: f"{statistics.mean(r['failed_runs'] for r in R):.1f}"),
          line("Searches, for each program", lambda R: f"{statistics.mean(len(r['searches']) for r in R):.1f}" if any("searches" in r for r in R) else "-"),
          line("Stopped by the limit of tool calls or tokens", lambda R: sum(r["end"] != "finish" for r in R)), "",
          "| Help | Right with it | Right without it | Gain | Luck |", "|---|---|---|---|---|"]
    result = {}
    for name, which in HELPS.items():
        good, n, others, m, chance = compare(rows, which)
        if n:
            result[name] = (good - others, n, chance)
            L.append(f"| {name} | {good} of {n} | {others} of {m} | {good - others:+d} | {'below 1' if chance < 0.01 else f'{100 * chance:.0f}'} in 100 |")
    if not result:
        L = L[:-3]
    L += looked_up(rows) + ["", "What went wrong:", ""]
    for w in ways:
        for r in rows:
            if r["way"] == w and not solved(r):
                L.append(f"- {w}, {r['name']}: " + "; ".join(f"{k}: {v}" for k, v in r["test"]["checks"].items() if v is not True).replace("\n", " ")[:220])
    if L[-1] == "":
        L.append("- nothing")
    L += ["", "Rule fixed before the first run: with fewer than 5 wrong programs in the short way the exam is too easy to show a gain. The library goes on from the easy to the hard tasks if it costs at most 2 right programs. "
          "A help goes into the pipeline if its luck is below 5 in 100. If not, the short text without a library stays."]
    size, wrong = tries * len(names) * len(languages), sum(r["way"] == "short" and not solved(r) for r in rows)
    if result and "short" in ways and all(sum(r["way"] == w for r in rows) >= size for w in ways):           # no verdict before everything is there that was started
        if wrong < 5:
            L += ["", f"**Only {wrong} programs of the short way were wrong: too easy to show a gain.**"]
            if exam == "code" and "The library" in result:
                gain, n, _ = result["The library"]
                L += ["", f"**The library: {gain:+d} right programs of {n}. {'It goes on to the hard tasks' if gain >= -2 else 'Look at the reasons before the hard tasks'}.**"]
        else:
            L += [x for name, (gain, n, chance) in result.items() for x in ("", f"**{name} {'goes into the pipeline' if chance < 0.05 else 'has no gain that can be shown, so it stays out'}: {gain:+d} right programs of {n}.**")]
    return "\n".join(L) + "\n"


# main -----------------------------------------------------------------------------------------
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


def write_report(out, who, exam_name, exam, rows, tries):
    text = report(who, exam_name, exam.languages, exam.names, rows, tries)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="ask the library three questions, no model")
    ap.add_argument("--report", action="store_true", help="only the table")
    ap.add_argument("--exam", choices=list(EXAMS), default="hard", help="whose tasks")
    ap.add_argument("--ways", nargs="+", choices=list(WAYS), default=list(WAYS))
    ap.add_argument("--tasks", nargs="+", help="only some of the tasks")
    ap.add_argument("--languages", nargs="+", help="only some of the languages")
    ap.add_argument("--tries", type=int, help="how often every program is written in every way, normally as often as in the exam")
    ap.add_argument("--jobs", type=int, default=3, help="programs that are written at the same time")
    ap.add_argument("--context", type=int, default=60000, help="tokens that one chat may hold before it has to end")
    ap.add_argument("--steps", type=int, help="tool calls that one chat may make, normally as many as in the exam. With other limits than in the exam all programs are written anew")
    ap.add_argument("--role", default="coder", help="section of config.json")
    args = ap.parse_args()
    exam = EXAMS[args.exam]()
    tries, steps = args.tries or exam.tries, args.steps or exam.steps
    for given, known, what in ((args.tasks, exam.names, "task"), (args.languages, exam.languages, "language")):
        for x in given or ():
            if x not in known:
                ap.error(f"there is no {what} {x} in the {args.exam} exam. There are: {', '.join(known)}")
    if args.report:
        folders = sorted(glob.glob(os.path.join(RESULTS, f"help_v{VERSION}_{args.exam}_*")))
        for out in folders:
            with open(os.path.join(out, "tries.jsonl"), encoding="utf-8") as f:
                print(write_report(out, os.path.basename(out).removeprefix(f"help_v{VERSION}_{args.exam}_"), args.exam, exam, [json.loads(x) for x in f], tries))
        return None if folders else print(f"There are no results with the {args.exam} exam yet.")
    from llm import load_config
    from rag.zim_search import reader
    cfg = load_config()
    if args.check:
        ask = reader(open_library(cfg))
        for query in ("numpy fromfile uint16 little endian", "Julia BigFloat setprecision", "OpenMP reduction array C++"):
            _, about = ask(query)
            print(f"\n\"{query}\", {about['seconds']} s, sorted by {about['ranking']}:\n" + ("\n".join("  " + f for f in about["found"]) or "  nothing found"))
        for way in WAYS:
            print(("\n" if way == "short" else "") + f"{way}: {len(instructions(way).split())} words")
        return print(f"\n{len(exam.names)} tasks of the {args.exam} exam in {len(exam.languages)} languages, {tries} tries, {len(WAYS)} ways: {len(exam.names) * len(exam.languages) * tries * len(WAYS)} programs.")
    mode, note = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))              # nobody can read the answers
    print(f"[sandbox] {note}")
    if mode != "bwrap":
        raise SystemExit("This exam runs programs that a model has written, so it needs the sandbox: sudo apt install bubblewrap")
    from step5_agent import code_version
    from step6_ideas import make_model
    from tools.export_runs import clean
    model = make_model(cfg, args.role)
    info = model.server_info()
    if "error" in info:
        raise SystemExit("No model answers. Start one first.")
    who, eyes = re.sub(r"(-\d+-of-\d+)?\.gguf$", "", os.path.basename(str(info.get("model_path")))), bool((info.get("modalities") or {}).get("vision"))
    effort = os.environ.get("EFFORT", "medium")            # exam.sh hands it on to servers/pc/start_glimmer.sh, the server itself does not tell it
    if effort != "medium":
        who += "_" + re.sub(r"\W", "", effort)
    elif args.context > 85000:                             # medium with the room of xhigh. The first medium run (85,000) keeps its folder
        who += "_room"
    if exam.needs_eyes and not eyes:
        raise SystemExit(f"{who} runs without its picture file, so it cannot see its pictures. For Muse: see servers/pc/start_glimmer.sh")
    server = {k: info.get(k) for k in ("build_info", "n_ctx", "total_slots")}
    ask = reader(open_library(cfg)) if any(WAYS[w][1] for w in args.ways) else None
    base, version, texts = os.path.join(RUNS, args.exam, who), code_version(), {w: instructions(w) for w in args.ways}

    def known(job):
        """The record of a program that is there already, also from the exam itself if it was written under the same conditions."""
        name, *_, way = job
        r = read_record(os.path.join(base, way, name))
        if r and (r["max_context"], r.get("max_steps", exam.steps)) != (args.context, steps):
            raise SystemExit(f"{way}, {name} was written with other limits. Use the same --context and --steps, or move {base} away.")
        if r is None and way == "short" and steps == exam.steps and (r := read_record(os.path.join(exam.runs, who, name))):
            if r.get("max_context") != args.context or r.get("server") != server:
                return None
            r = {**r, "files": exam.written(r), "from_the_exam": True}
        return r

    def write(job):
        name, task, lang, k, way = job
        folder, started = os.path.join(base, way, name), time.time()
        work = os.path.join(folder, "work")
        exam.fill(work, task, k)
        shop = Workshop(work, mode, eyes=eyes, library=ask if WAYS[way][1] else None, look_first=LOOK_FIRST, **exam.limits(task))
        r = build(model, texts[way], exam.e.task_text(task, lang), shop, os.path.join(folder, "transcript.md"), max_steps=steps + LOOK_FIRST * WAYS[way][1], max_context=args.context)
        record = {"name": name, "task": task, "lang": lang, "try": k, "way": way, "started": round(started, 1), "date": dt.date.today().isoformat(), "max_context": args.context, "max_steps": steps, "effort": effort, "server": server, "code_version": version, **r,
                  "files": exam.files(work, task, lang)}
        save_record(folder, record)
        return record
    jobs = [(f"{task}_{lang}_{k}", task, lang, k, way) for k in range(1, tries + 1) for lang in args.languages or exam.languages for task in args.tasks or exam.names for way in args.ways]
    todo = [j for j in jobs if known(j) is None]
    lent = sum(bool((known(j) or {}).get("from_the_exam")) for j in jobs)
    print(f"[model] {who}: {len(jobs)} programs, {len(jobs) - len(todo)} are there already" + (f", {lent} of them from the {args.exam} exam itself" if lent else ""), flush=True)
    pool = ThreadPoolExecutor(args.jobs)
    try:
        for n, f in enumerate(as_completed([pool.submit(write, j) for j in todo]), 1):
            r = f.result()
            print(f"[{n}/{len(todo)}] {r['way']}, {r['name']}: {'done' if r['end'] == 'finish' else 'stopped by the ' + r['end']}, {r['seconds'] / 60:.1f} min, {r['tokens']:,} tokens, {r['steps']} tool calls"
                  + (f", {len(r['searches'])} searches" if "searches" in r else ""), flush=True)
    except (KeyboardInterrupt, RuntimeError) as e:
        sandbox.stop_all()
        print(f"\n{'Stopped.' if isinstance(e, KeyboardInterrupt) else 'The server does not answer: ' + str(e)[:300]}\nThe same line goes on with the programs that are missing.", flush=True)
        os._exit(1)                                       # the other chats do not wait for their answers
    pool.shutdown()

    print("\nNow plain code tests every program, one after the other.", flush=True)
    out, rows = os.path.join(RESULTS, f"help_v{VERSION}_{args.exam}_{who}"), []
    there = {j[:4] for j in jobs} | {(r["name"], r["task"], r["lang"], r["try"]) for f in glob.glob(os.path.join(base, "*", "*", "record.json")) if (r := read_record(os.path.dirname(f)))}      # also those of an earlier, longer run
    order = [(name, task, lang, k, way) for name, task, lang, k in sorted(there, key=lambda j: (j[3], list(exam.languages).index(j[2]), list(exam.names).index(j[1]))) for way in WAYS]
    for job in order:
        name, task, lang, k, way = job
        r, folder = known(job), os.path.join(base, way, name)
        if r is None:
            continue
        if "test" not in r:
            r["test"] = exam.test(r["files"], os.path.join(folder, "test"), task, lang, k, mode)
            if not r.get("from_the_exam"):
                save_record(folder, r)
        t = r["test"]
        print(f"{way}, {name}: " + (f"right, {t['program_seconds']} s" if t["solved"] else "; ".join(f"{a}: {b}" for a, b in t["checks"].items() if b is not True)[:300]), flush=True)
        if not r.get("from_the_exam"):                    # the programs of the exam itself are in its own results
            place = os.path.join(out, "programs", way, name)
            shutil.rmtree(place, ignore_errors=True)
            os.makedirs(place)
            for file, text in r["files"].items():
                with open(os.path.join(place, file), "w", encoding="utf-8", newline="\n") as f:
                    f.write(clean(text))
            if not t["solved"]:
                with open(os.path.join(folder, "transcript.md"), encoding="utf-8") as f, open(os.path.join(place, "transcript.md"), "w", encoding="utf-8", newline="\n") as g:
                    g.write(clean(f.read()))
        rows.append({"way": way, **{a: b for a, b in r.items() if a not in ("files", "source", "sources", "way")}})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tries.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(clean(json.dumps(r, ensure_ascii=False)) + "\n" for r in rows)
    print(f"\n{write_report(out, who, args.exam, exam, rows, tries)}\nSave it: git add results && git commit -m 'Help exam: {who}' && git pull --rebase && git push")


if __name__ == "__main__":
    main()
