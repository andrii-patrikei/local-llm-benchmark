"""Step 10: the team improves a real method, and a fixed scorer decides.

Until now the agents tested claims about a toy map. Here they work on the problem of the
paper: a better cluster() function for children nobody has seen. --task movement_own (the
default since Dec 22) compares every child with itself first (experiments/child_zscore) and
looks at the two feature sets that still have room. --task movement is the first night.

  ideas    a model proposes changes, one mechanism each. It sees the code of the best method so
           far and what was tried, with results. The laptop model writes the next ideas while
           the PC works on the current ones, so neither machine waits. An idea that is an
           earlier one in other words is not built again: the first night had far too many.
  build    --agents Qwen agents work side by side, each on its own idea, in its own folder
           and sandbox. Tools: run_python, read_file, score (--scores looks per idea), finish.
  judge    code, no model: runs cluster() in the sandbox on features WITHOUT labels and
           counts the hits outside. It closes the ways to win without a better method: the
           rows are shuffled (in the data file they lie in task order), a test row must get
           the same group when it comes with fewer others, the same input must give the same
           groups, and a file full of fitted numbers is refused.
  keep     an idea becomes the new best only if it wins again on fresh seeds (new folds, new
           starts) and all feature sets, child by child, by more than --z standard errors. If
           five seeds say "promising" (more than one standard error), it gets five more, up to
           --max-fresh. That doubles the chance of a real gain of half a point (26% to 52%);
           an idea without any effect passes in 0.4% instead of 0.2% of the tests.
  roles    --roles all: experts from five fields and a general writer take turns (roles.py,
           prompts/experts/). The builder is not told who had the idea, and the summary counts
           what each field brought. Without --roles all ideas come from the general prompt.
  sieve    before an idea is built, five raters guess what it is worth. The worst third is not built
           (sieve.py). It is on once its rule has passed a check (step11_roles.py sieve).
  dice     the control. One worker without a model tries the 320 settings of the voting maps
           (number, size, training, limit for outliers) in random order, by the same rules,
           on CPU cores that would be idle. If the models find nothing better than the dice,
           they were not needed.
  locked   27 children are never used here. --final scores the best method on them and
           writes every such look into results/locked_log.md and keeps the method it tested.

  python step10_improve.py --ideas 2                      # short test, about 15 minutes
  python step10_improve.py --hours 2 --roles all          # a block with expert roles (day.sh does this)
  python step10_improve.py --hours 1 --agents 0           # only the dice, needs no server
  python step10_improve.py --final                        # the honest number, use it rarely

Ctrl+C ends a run early: the ideas in work are finished first (a few minutes) and saved. Ctrl+C
twice ends it at once. The next run goes on with the same history, best method and waiting ideas,
so short blocks add up.

Output: runs/improve/<time>/summary.md (rewritten after every idea) and one folder per idea.
results/improve_own/ (first night: results/improve/) keeps what belongs in git: history.jsonl
(every idea with its scores and the clock limit), best.py, accepted/, waiting.json, experts.md.
"""
import argparse
import ast
import datetime as dt
import glob
import hashlib
import inspect
import itertools
import json
import os
import queue
import random
import re
import shutil
import signal
import sys
import threading
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import machine  # noqa: E402
import movement_lab as lab  # noqa: E402
import roles  # noqa: E402
import sandbox  # noqa: E402
import sieve  # noqa: E402
from step5_agent import Toolbox, code_version, cut  # noqa: E402

FILES = {p: os.path.join(HERE, "data", f"movement_{p}.npz") for p in ("dev", "locked")}
START = "from movement_lab import vote_links as cluster\n"


def setup(name="movement_own"):
    """Takes the rules of a task from tasks/<name>/task.json."""
    global TASK, KEEP, SCALE, SEARCH_SETS, SEARCH_SEEDS
    from tasks import load_task
    rules = load_task(name).improve
    TASK, SCALE, KEEP = name, rules["scale"], os.path.join(HERE, "results", rules["keep"])
    SEARCH_SETS, SEARCH_SEEDS = tuple(rules["search_sets"]), tuple(rules["search_seeds"])


setup()

RUNNER = r'''
import subprocess, sys
import numpy as np

def work(k, n):
    from cluster import cluster
    out = {}
    with np.load("jobs.npz") as f:
        for i in range(k, len(f["seed"]), n):
            A, B, seed = f[f"a{i}"], f[f"b{i}"], int(f["seed"][i])
            a, b = (np.asarray(g).astype(int) for g in cluster(A.copy(), B.copy(), seed))
            if i == k:
                a2, b2 = (np.asarray(g).astype(int) for g in cluster(A.copy(), B[:8].copy(), seed))
                if not np.array_equal(a, a2):
                    raise ValueError("the same training rows and seed gave different groups")
                if not np.array_equal(b[:8], b2):
                    raise ValueError("the group of a test row changed when other test rows were left out")
            out[f"a{i}"], out[f"b{i}"] = a, b
    np.savez(f"groups_{k}.npz", **out)

if __name__ == "__main__":
    if len(sys.argv) == 3:
        work(int(sys.argv[1]), int(sys.argv[2]))
    else:
        n = int(sys.argv[1])
        ps = [subprocess.Popen([sys.executable, "runner.py", str(k), str(n)], stderr=subprocess.PIPE, text=True) for k in range(n)]
        errors = [p.communicate()[1] for p in ps]
        bad = [e for p, e in zip(ps, errors) if p.returncode]
        if bad:
            sys.exit(bad[0][-1500:])
'''


# judge --------------------------------------------------------------------------------
def refuse(code):
    """Why a file is not scored, or None. A method may have settings, but not fitted values
    (class means worked out with the labels would win everywhere and cluster nothing)."""
    try:
        values = [n.value for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Constant)]
    except (SyntaxError, ValueError) as e:
        return f"{type(e).__name__}: {e}"
    fitted = [v for v in values if isinstance(v, float) and len(f"{v:.17g}".split("e")[0].replace(".", "").strip("-0")) >= 3]
    if len(fitted) > 12 or any(isinstance(v, (str, bytes)) and len(v) > 3000 for v in values):
        return "refused: the file carries a table of numbers or a long text. A method must work out everything from Ztr."
    return None


def features(name, part="dev", scale=None):
    """(X, y, child) of a feature set; scale "own": every child compared with itself."""
    X, y, child = lab.load(name, FILES[part])
    return (lab.own_scale(X, child) if (scale or SCALE) == "own" else X), y, child


class Judge:
    """Runs a cluster.py on fixed splits and counts hits. The code only gets features."""

    def __init__(self, folder, mode="none", threads=2, timeout=300, sets=None):
        self.folder, self.mode, self.threads, self.timeout, self.sets = folder, mode, threads, timeout, sets
        self.cache, self.lock, self.count = {}, threading.Lock(), 0
        os.makedirs(folder, exist_ok=True)

    def splits(self, seeds, part, sets=None, scale=None):
        """(set, Ztr, Zte, seed, ytr, yte, test children) for every set, seed and fold. The rows
        are shuffled: in the files they lie in task order, so a row number would give the task."""
        for name in sets or self.sets or SEARCH_SETS:
            X, y, child = features(name, "dev", scale)
            if part == "locked":
                T, yt, ct = features(name, "locked", scale)
                for s in seeds:
                    r = np.random.default_rng([s, 99])
                    tr, te = r.permutation(len(y)), r.permutation(len(yt))
                    yield (name, *lab.standardize(X[tr], T[te]), s, y[tr], yt[te], ct[te])
                continue
            for s in seeds:
                for k, te in enumerate(lab.folds(child, s)):
                    r = np.random.default_rng([s, k])
                    tr, te = r.permutation(np.setdiff1d(np.arange(len(y)), te)), r.permutation(te)
                    yield (name, *lab.standardize(X[tr], X[te]), s, y[tr], y[te], child[te])

    def run(self, code, seeds, part="dev", sets=None, scale=None):
        """{ok, mean, sets, child: {name: accuracy}, seconds} or {ok: False, error}"""
        used = tuple(sets or self.sets or SEARCH_SETS)
        key = (hashlib.sha256(code.encode()).hexdigest()[:12], tuple(seeds), part, used, scale)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            why = refuse(code)
            if why:
                self.cache[key] = {"ok": False, "error": why, "seconds": 0.0}
                return self.cache[key]
            self.count += 1
            d = os.path.join(self.folder, f"judge_{self.count:03d}")
        os.makedirs(d)
        jobs = list(self.splits(seeds, part, used, scale))
        arrays = {"seed": np.array([j[3] for j in jobs])}
        for i, j in enumerate(jobs):
            arrays[f"a{i}"], arrays[f"b{i}"] = j[1], j[2]
        np.savez(os.path.join(d, "jobs.npz"), **arrays)                 # no labels in here
        for name, text in (("cluster.py", code), ("runner.py", RUNNER)):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(text)
        for f in lab_files():
            shutil.copy(f, d)
        t = time.time()
        env = dict(os.environ, PYTHONPATH=os.path.realpath(d), PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        rc, _, err = sandbox.run([sys.executable, "runner.py", str(self.threads)], d, self.mode, self.timeout, env=env)
        out = {"ok": False, "error": (err or f"exit code {rc}").strip()[-1200:], "seconds": round(time.time() - t, 1)}
        if rc == 0:
            try:
                g = {}
                for k in range(self.threads):
                    with np.load(os.path.join(d, f"groups_{k}.npz")) as f:
                        g.update({n: f[n] for n in f.files})
                hit = [lab.hits(g[f"a{i}"], g[f"b{i}"], j[4], j[5]) for i, j in enumerate(jobs)]
                sets = {s: float(np.concatenate([h for h, j in zip(hit, jobs) if j[0] == s]).mean()) for s in used}
                names, h = np.concatenate([j[6] for j in jobs]), np.concatenate(hit)
                out = {"ok": True, "mean": float(np.mean(list(sets.values()))), "sets": sets, "seconds": out["seconds"],
                       "child": {str(c): float(h[names == c].mean()) for c in sorted(set(names))}}
            except (ValueError, KeyError, OSError) as e:
                out["error"] = f"{type(e).__name__}: {e}"
        shutil.rmtree(d, ignore_errors=True)
        with self.lock:
            self.cache[key] = out
        return out


def lab_files():
    import som_core
    so = som_core.library_path()
    return [os.path.join(HERE, "movement_lab.py"), os.path.join(HERE, "som_core.py")] + ([so] if so else [])


def write_data(folder):
    """The data file of the agents: the 54 children for work, scaled as in the judge."""
    path = os.path.join(folder, "movement_dev.npz")
    with np.load(FILES["dev"]) as f:
        np.savez_compressed(path, **{k: features(k[2:])[0] if k.startswith("X_") else f[k] for k in f.files})
    return path


def compare(new, old):
    """Paired over the children: mean difference, its standard error, children better / worse."""
    d = np.array([new["child"][c] - old["child"][c] for c in new["child"]])
    return {"diff": float(d.mean()), "se": float(d.std(ddof=1) / len(d) ** 0.5), "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum())}


def merge(results):
    """Several looks at the same method on different seeds as one result."""
    return {"mean": float(np.mean([r["mean"] for r in results])), "child": {c: float(np.mean([r["child"][c] for r in results])) for c in results[0]["child"]}}


def fresh_test(judge, code, old, number, step=5, most=20, z=3):
    """New seeds and all feature sets. A promising result gets more seeds instead of being thrown away."""
    A, B, out = [], [], None
    for k in range(0, most, step):
        seeds = range(1000 + 100 * number + k, 1000 + 100 * number + k + step)
        a, b = (judge.run(c, seeds, sets=lab.SETS) for c in (code, old))
        if not (a["ok"] and b["ok"]):
            break
        A, B = A + [a], B + [b]
        c = compare(merge(A), merge(B))
        out = {**{n: round(v, 5) for n, v in c.items()}, "seeds": [1000 + 100 * number, seeds[-1]], "mean": round(merge(A)["mean"], 5), "best": round(merge(B)["mean"], 5)}
        if not c["se"] < c["diff"] <= z * c["se"]:
            break
    return out


# ideas --------------------------------------------------------------------------------
def outcome(h):
    """What happened to an idea, in a few words."""
    if h.get("sieve") == "skipped":
        return "judged to be worse, not built"
    if "looks" not in h and not h.get("running"):
        return "waiting"
    if h.get("search") is not None:
        return f"{h['search'] - h['search_best']:+.4f}"
    if h.get("running"):
        return "being built"
    if h.get("looks"):
        return "crashed"
    return "run failed" if h.get("summary", "").startswith("run failed") else "dropped by the agent after its own tests"


def tried_text(history, limit=25, titles=200):
    """The list the idea writers see. The reason an idea failed is worth more than its score.
    Older ideas are listed with their title only, so that they are not proposed again."""
    lines, older = [], history[:-limit][-titles:]
    if older:
        lines = ["Older ideas, title and result:", *(f"- {h['title']}{': ' + h['change'][:90] if h.get('by') == 'dice' else ''} [{outcome(h)}{', KEPT' if h.get('accepted') else ''}]"
                                                     for h in older), "The latest ideas:"]
    for h in history[-limit:]:
        r = outcome(h)
        r += " on the search seeds" if h.get("search") is not None else ""
        if h.get("fresh"):
            r += f", {h['fresh']['diff']:+.4f} on fresh seeds"
        lines.append(f"- {h['title']}: {h['change'][:180]} [{r}{', KEPT' if h.get('accepted') else ''}]")
        why = " ".join(h.get("summary", "").split())
        if why and not why.startswith("run failed"):
            k = next((i for i in map(why.lower().find, ("most likely reason", "likely reason", "because")) if i >= 0), -1)
            lines.append(f"  The builder says: {why[k:k + 220] if k >= 0 else why[-220:]}")
    return "\n".join(lines) or "- nothing yet"


def method_text(code):
    """A method as the idea writers see it: its code and the code of the lab functions behind it.
    With the name alone ("vote_links") they would have to guess what there is to change."""
    known = {n: inspect.getsource(f) for n, f in vars(lab).items() if inspect.isfunction(f) and f.__module__ == lab.__name__}
    used, todo = [], [n for n in known if re.search(rf"\b{n}\b", code)]
    while todo:
        n = todo.pop(0)
        if n not in used:
            used.append(n)
            todo += [m for m in known if m != n and re.search(rf"\b{m}\(", known[n])]
    return f"```python\n{code}\n```" + (f"\nThe lab functions it uses:\n```python\n{chr(10).join(known[n] for n in used)}```" if used else "")


def twin(model, idea, earlier, near=4):
    """The earlier idea that is the same change in other words, or None. Shared words find the
    nearest ones, the model decides."""
    from rag.notebook import similarity
    from step7_lead_rag import extract_json

    def text(h):
        return f"{h['title']}. {h['change']}"
    close = sorted(earlier, key=lambda h: -similarity(text(idea), text(h)))[:near]
    if not close:
        return None
    with open(os.path.join(HERE, "prompts", "twins_v1.md"), encoding="utf-8") as f:
        system = f.read()
    user = "Earlier proposals:\n" + "\n".join(f"{c}: {text(h)}" for c, h in zip("ABCDEFGH", close)) + f"\n\nNew proposal: {text(idea)}"
    a = extract_json(model.chat(system, user, max_tokens=200)["answer"])
    k = "ABCDEFGH".find((str(a.get("same_as") or "") if isinstance(a, dict) else "").strip().upper()[:1] or "-")
    return close[k] if 0 <= k < len(close) else None


def propose(model, n, task, best_code, best_mean, history, max_tokens=3500, role=None, again=()):
    """Asks a model for n ideas. Returns (new ideas, ideas that repeat earlier ones, the view of the role)."""
    from rag.notebook import similarity
    from step7_lead_rag import extract_json
    with open(os.path.join(HERE, "prompts", "ideas_v3.md" if role else "ideas_v1.md"), encoding="utf-8") as f:
        system = f.read().replace("{n}", str(n))
    user = (f"{task.full_context}\n{task.api}\n\nCurrent best method, mean accuracy {best_mean:.4f}:\n{method_text(best_code)}\n\n"
            f"Already tried (difference to the best at that time):\n{tried_text(history)}\n\n")
    if again:
        user += "These were proposed again in other words and not built. Do not propose them a third time:\n" + "\n".join(f"- {t}" for t in again) + "\n\n"
    if role:                                        # last, so that the server reads the shared part only once
        user += f"{roles.field_text(role)}\n\n"
    r = model.chat(system, user + f"Propose exactly {n} new ideas.", max_tokens=max_tokens)
    parsed, new, old = extract_json(r["answer"]), [], []
    parsed = parsed if isinstance(parsed, dict) else {}
    for i in parsed.get("ideas") or []:
        idea = {k: str(i.get(k) or "").strip() for k in ("title", "change", "why")} if isinstance(i, dict) else {}
        if not (idea.get("title") and idea.get("change")):
            continue
        if role:
            idea.update(principle=str(i.get("principle", "")).strip(), part=next((p for p in roles.PARTS if p in str(i.get("part", "")).lower()), "other"))
        near = max((similarity(idea["change"], h["change"]) for h in history + new), default=0)
        (new if near < 0.6 else old).append(idea)
    return new, old, str(parsed.get("view", ""))


def dice(done):
    """The next random setting of the voting maps that is not in `done`, as (idea, code)."""
    limits = (0, 1, 1.5, 2) if SCALE == "own" else (0, 2, 3, 4)         # own scale: no value is larger than 2.5
    grid = list(itertools.product((5, 10, 20, 30), (4, 5, 6, 7, 8), (50, 100, 200, 400), limits))
    np.random.default_rng(0).shuffle(grid)
    for maps, size, passes, limit in (tuple(int(v) if v == int(v) else float(v) for v in g) for g in grid):
        text = f"vote_links with maps={maps}, size={size}, passes={passes}, features {f'limited to {limit} sd' if limit else 'as they are'}"
        if text not in done:
            code = ("import numpy as np\nfrom movement_lab import vote_links\n\n\ndef cluster(Ztr, Zte, seed):\n"
                    + (f"    Ztr, Zte = np.clip(Ztr, -{limit}, {limit}), np.clip(Zte, -{limit}, {limit})\n" if limit else "")
                    + f"    return vote_links(Ztr, Zte, seed, maps={maps}, size={size}, passes={passes})\n")
            return {"title": "dice", "change": text, "why": "", "by": "dice"}, code
    return None, None


# build --------------------------------------------------------------------------------
def tool(name, text, props, required):
    return {"type": "function", "function": {"name": name, "description": text, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": required}}}


TOOLS = [
    tool("run_python", "Run a Python script in the working folder (movement_lab and the data of 54 children are there). Returns exit "
         "code, stdout and stderr.", {"code": "the complete script", "purpose": "one line: what this run checks"}, ["code"]),
    tool("read_file", "Read a text file in the working folder, e.g. movement_lab.py or best.py.", {"name": "file name"}, ["name"]),
    tool("score", "The fixed scorer: accuracy on children the function has not seen, all five feature sets. Limited number of calls.",
         {"code": "the complete Python file with def cluster(Ztr, Zte, seed)", "note": "one line: what is new in this version"}, ["code"]),
    tool("finish", "End the work on this idea.", {"summary": "what was built, what the scores say, the likely reason"}, ["summary"]),
]


def build(coder, idea, best, judge, folder, args, task, mode):
    """One agent works on one idea. Returns {versions: [...], summary, tokens}."""
    box = Toolbox(folder, args.timeout, sandbox_mode=mode, threads=2)
    for f in [*lab_files(), args.data]:
        shutil.copy(f, folder)
    with open(os.path.join(folder, "best.py"), "w", encoding="utf-8") as f:
        f.write(best["code"])
    with open(os.path.join(HERE, "prompts", "improver_v2.md"), encoding="utf-8") as f:
        system = f.read()
    for k, v in (("max_steps", args.max_steps), ("scores", args.scores), ("timeout", args.timeout), ("sets", ", ".join(SEARCH_SETS))):
        system = system.replace("{" + k + "}", str(v))
    log = open(os.path.join(folder, "transcript.md"), "w", encoding="utf-8")
    log.write(f"# {idea['title']}\n\n{idea['change']}\n\nWhy: {idea['why']}\n\n")
    base = judge.run(best["code"], SEARCH_SEEDS)
    messages = [{"role": "system", "content": system}, {"role": "user", "content":
                f"{task.context}\n{task.api}\n\nCurrent best method (best.py), mean accuracy {base['mean']:.4f}:\n```python\n{best['code']}\n```\n\n"
                f"The idea to build:\nTitle: {idea['title']}\nChange: {idea['change']}\nWhy: {idea['why']}"}]
    out, used, nudges, context = {"versions": [], "summary": "", "tokens": 0}, 0, 0, 0
    while used <= args.max_steps:
        if used == args.max_steps or context >= args.max_context:
            messages.append({"role": "user", "content": "Limit reached. Call finish now."})
            used = args.max_steps
        r = coder.chat_tools(messages, TOOLS)
        messages.append(r["message"])
        out["tokens"] += r["completion_tokens"]
        context = r["prompt_tokens"] + r["completion_tokens"]
        if not r["tool_calls"]:
            nudges += 1
            if nudges > 2 or used == args.max_steps:
                break
            messages.append({"role": "user", "content": "Please use a tool: run_python, score or finish."})
            continue
        done = False
        for c in r["tool_calls"]:
            used += 1
            try:
                a = json.loads(c["arguments_text"] or "{}")
            except json.JSONDecodeError as e:
                a, text = {}, f"Your arguments were not valid JSON ({e}). Try again."
            else:
                if c["name"] == "finish":
                    out["summary"], text, done = str(a.get("summary", "")), "Done.", True
                elif c["name"] == "score":
                    text = score_text(judge, a, base, out["versions"], args.scores, folder)
                elif c["name"] in ("run_python", "read_file"):
                    text = box.call(c["name"], c["arguments_text"])[0]
                else:
                    text = f"Unknown tool '{c['name']}'."
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})
            log.write(f"## {c['name']} {a.get('purpose') or a.get('note') or a.get('name') or ''}\n\n"
                      + (f"```python\n{a['code']}\n```\n\n" if a.get("code") else "") + f"```\n{cut(text)}\n```\n\n")
            log.flush()
        if done or used > args.max_steps:
            break
    log.write(f"## Summary\n\n{out['summary']}\n")
    log.close()
    return out


def score_text(judge, a, base, versions, limit, folder):
    if len(versions) >= limit:
        return "No score calls left for this idea. Call finish."
    code = str(a.get("code", ""))
    if "def cluster" not in code and "as cluster" not in code:
        return "The file must define cluster(Ztr, Zte, seed). Nothing was scored."
    n = len(versions) + 1
    with open(os.path.join(folder, f"cluster_{n}.py"), "w", encoding="utf-8") as f:
        f.write(code)
    r = judge.run(code, SEARCH_SEEDS)
    versions.append({"code": code, "note": str(a.get("note", "")), "result": r})
    left = f"Score calls left: {limit - n}."
    if not r["ok"]:
        return f"It failed after {r['seconds']} s:\n{r['error']}\n{left}"
    c = compare(r, base)
    return (f"mean {r['mean']:.4f}, best so far {base['mean']:.4f} on the same seeds: {c['diff']:+.4f} (standard error {c['se']:.4f}; "
            f"children better / worse: {c['better']} / {c['worse']})\n"
            + "\n".join(f"  {s:9s} {v:.4f}  ({v - base['sets'][s]:+.4f})" for s, v in r["sets"].items()) + f"\ntime {r['seconds']} s. {left}")


# keep ---------------------------------------------------------------------------------
def read_history():
    path = os.path.join(KEEP, "history.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def read_best():
    path = os.path.join(KEEP, "best.py")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return {"code": f.read(), "name": os.path.relpath(path, HERE)}
    return {"code": START, "name": "vote_links"}


def read_proposals(out):
    """Every idea that was written for this task: from the runs on this machine, else from their copies in git."""
    files = {os.path.basename(os.path.dirname(p)): p for folder in (os.path.join(HERE, "results", "improve_runs"), out)
             for p in glob.glob(os.path.join(folder, "*", "proposals.jsonl"))}
    rows = []
    for name in sorted(files):
        with open(files[name], encoding="utf-8") as f:
            rows += [json.loads(x) for x in f if x.strip()]
    return [r for r in rows if r.get("task") == TASK]


def experts(out, per_hour=0):
    """Writes experts.md, the comparison over all blocks. Returns its lines (empty without roles)."""
    rows, written = read_history(), read_proposals(out)
    L = roles.so_far(rows, written, per_hour)
    if L:
        L += ["", *sieve.report(rows, written)]
        with open(os.path.join(KEEP, "experts.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(L) + "\n")
    return L


def waiting(ideas=None):
    """Ideas that were written but not built when a run ended. With a list: keep them for the next run."""
    path = os.path.join(KEEP, "waiting.json")
    if ideas:
        os.makedirs(KEEP, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(ideas, f, ensure_ascii=False, indent=1)
    elif os.path.exists(path):
        if ideas is None:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        os.remove(path)
    return []


def control(rows):
    """Models against dice: how many looks, how many kept, the best gain on the search seeds."""
    L = ["## Were the models better than chance?", "", "| Ideas from | Ideas | Looks | Better on the search seeds | Kept | Best gain on the search seeds |", "|---|---|---|---|---|---|"]
    for name, sel in (("the models", [h for h in rows if h["by"] != "dice"]), ("dice (random settings)", [h for h in rows if h["by"] == "dice"])):
        gain = [h["search"] - h["search_best"] for h in sel if h["search"] is not None]
        L.append(f"| {name} | {len(sel)} | {sum(h['looks'] for h in sel)} | {sum(g > 0 for g in gain)} | {sum(h['accepted'] for h in sel)} | "
                 + (f"{max(gain):+.4f} |" if gain else "none |"))
    return L + [""]


def summary(folder, rows, start, best, info, proposals=()):
    everything, rows = rows, [h for h in rows if h["by"] != "dice" or h["accepted"] or h.get("fresh")]
    who = roles.table(everything, proposals)
    if who:
        who = ["## Who had the good ideas in this run?", "", *who, "", roles.NOTE + " All runs together: experts.md in the results.", "",
               *roles.table(everything, proposals, "role"), "", *roles.table(everything, proposals, "part"), ""]
    L = [f"# Improvement run {os.path.basename(folder)}", "",
         f"{len(everything)} ideas in {info['minutes']} minutes ({info['per_hour']:.0f} of the models per hour), {info['agents']} agents, ideas by {info['ideas_from']}. "
         f"Start {start['mean']:.4f}, best now {best['mean']:.4f} (search seeds; this number is optimistic, --final is the honest one). {info['machine']}".rstrip(), "",
         *control(everything), *who, *sieve.report(everything, proposals), "## Ideas", "",
         "| # | Idea | By | Looks | Search seeds | Fresh seeds (standard error) | Children better / worse | Kept |", "|---|---|---|---|---|---|---|---|"]
    for h in rows:
        s, f = outcome(h), h.get("fresh")
        L.append(f"| {h['id']} | {(h['change'] if h['by'] == 'dice' else h['title'])[:90]} | {h.get('role') or h['by']} | {h['looks']} | {s} | " + (f"{f['diff']:+.4f} ({f['se']:.4f}) | {f['better']} / {f['worse']}" if f else "not run | ")
                 + f" | {'**yes**' if h['accepted'] else 'no'} |")
    L += ["", "Fresh seeds are only run for ideas that beat the best on the search seeds. Of the dice, only those are listed.", ""]
    L += [f"- **{h['title']}**: {h['summary'][:400]}" for h in rows if h["summary"]]
    with open(os.path.join(folder, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def log_proposals(folder, proposals, lock, rows):
    """Every idea that was written, also the repeats: runs/improve/<time>/proposals.jsonl. The view of the
    role is only kept there."""
    with lock:
        with open(os.path.join(folder, "proposals.jsonl"), "a", encoding="utf-8") as f:
            for status, idea in rows:
                view = idea.pop("view", "")
                proposals.append({"task": TASK, "status": status, **idea})
                f.write(json.dumps({**proposals[-1], "view": view}, ensure_ascii=False) + "\n")


def improve(args):
    """One run. Ctrl+C ends it cleanly from the first second on."""
    todo, halt = queue.Queue(), threading.Event()

    def ctrl_c(*_):
        if halt.is_set():
            if not todo.empty():
                waiting(list(todo.queue))
            print("\n[stop] At once. Unfinished work is lost, everything else is saved.", flush=True)
            sandbox.stop_all()
            os._exit(130)
        halt.set()
        print("\n[stop] " + ("The ideas in work are finished first, which takes a few minutes. Ctrl+C again stops at once." if args.agents else
                             "The dice end here. Their finished settings are saved."), flush=True)
    if threading.current_thread() is not threading.main_thread():
        return run(args, todo, halt)
    before = signal.signal(signal.SIGINT, ctrl_c)
    try:
        return run(args, todo, halt)
    finally:
        signal.signal(signal.SIGINT, before)


def run(args, todo, halt):
    from llm import load_config
    from step6_ideas import make_model
    from tasks import load_task
    mode, note = sandbox.resolve_mode(args.sandbox, hide=[HERE])        # the labels, earlier ideas and their programs
    print(f"[sandbox] {note}")
    writers, coder, task = [], None, load_task(TASK)
    if args.agents:
        cfg = load_config()
        coder = make_model(cfg, "coder", None)
        if "error" in coder.server_info():
            raise SystemExit("Cannot reach the coder server (Qwen on the PC, port 8081). Is it running?")
        for name in args.ideas_from.split(","):
            m = make_model(cfg, name, False if name == "coder" else None) if name in cfg else None
            if m is None or "error" in m.server_info():
                print(f"[ideas] {name}: not in config.json or not running, skipped")
            else:
                writers.append((name, m))
        helper = make_model(cfg, "coder", False)            # finds ideas that were tried in other words
        writers = writers or [("coder", helper)]
    folder = os.path.join(args.out, dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    while os.path.exists(folder):                           # another run has started in the same second
        folder += "b"
    os.makedirs(folder)
    args.data = write_data(folder)
    judge = Judge(os.path.join(folder, "judge"), mode, args.judge_threads, args.judge_timeout)
    history, best, lock = read_history(), read_best(), threading.Lock()
    print(f"[start] scoring the current best ({best['name']}) ...", flush=True)
    first = judge.run(best["code"], SEARCH_SEEDS)
    if not first["ok"]:
        raise SystemExit(f"The current best does not run:\n{first['error']}")
    best["mean"] = first["mean"]
    print(f"[start] {TASK}: {best['mean']:.4f} on the search seeds ({', '.join(SEARCH_SETS)}), {first['seconds']} s per look")
    t0, stop, rows, given = time.time(), threading.Event(), [], [0]
    turns = roles.Turns(roles.teams(args.roles), len(history), Counter(h.get("role") for h in history)) if args.roles else None
    batch, proposals, again = args.batch or (2 if turns else 4), [], []
    sieving = bool(args.agents) and (args.sieve == "on" or args.sieve == "auto" and sieve.passed())
    pool, sifting, rng = [], threading.Lock(), random.Random(len(history))       # pool: ideas that wait for the sieve
    skipped = [{**p, "sieve": "skipped"} for p in read_proposals(args.out) if p["status"] == "skipped"]
    info = {"agents": args.agents, "ideas_from": ", ".join([n for n, _ in writers] + (["dice"] if args.dice else [])) + (", with the sieve" if sieving else ""), "machine": ""}
    if args.agents:
        print(f"[sieve] {'on' if sieving else 'off'}")
        for i in waiting():                                 # written in an earlier run, not built yet
            if sieving and "sieve" not in i:
                pool.append(i)
            else:
                todo.put(i)
        waiting([])

    def time_left():
        return not halt.is_set() and (not args.hours or time.time() - t0 < args.hours * 3600)

    def sift(last):
        """Lets the raters judge the pool when it is large enough. Returns [(status, idea)]."""
        with sifting:
            ideas = list(pool)
            if not ideas or len(ideas) < sieve.BATCH and not last:
                return []
            with lock:
                code, mean = best["code"], best["mean"]
            build, bad = sieve.sort_out(helper, task, mean, method_text(code), ideas, rng)
            with lock:
                skipped.extend(bad)
                del pool[:len(ideas)]
            print(f"[sieve] {len(ideas)} ideas judged, {len(bad)} not built: {'; '.join(i['title'] for i in bad)}", flush=True)
            return [("new", i) for i in build] + [("skipped", i) for i in bad]

    def writer(k, name, model):
        fails = 0
        while not stop.is_set() and time_left() and fails < 15:         # nothing new 15 times: out of ideas, or the server is gone
            if todo.qsize() >= args.agents * (2 if sieving else 1):
                stop.wait(1)
                continue
            with lock:
                code, mean = best["code"], best["mean"]
                seen = [*skipped, *(h for h in history if h["by"] != "dice" or h.get("accepted")), *todo.queue, *pool]
                team, role = turns.next() if turns else ("", None)
            tag, ideas, twins = {"by": name, "team": team, "role": role["name"]} if role else {"by": name}, [], []
            try:
                found, repeats, view = propose(model, batch, task, code, mean, seen, args.idea_tokens, role, again[-15:])
                for i in found:
                    old = twin(helper, i, [h for h in seen if h["by"] != "dice"] + ideas)
                    if old:
                        twins.append({**i, "twin_of": old["title"]})
                        again.append(f"{i['title']}: the same as \"{old['title']}\" [{outcome(old)}]")
                    else:
                        ideas.append({**i, **tag, "view": view})
            except Exception as e:
                repeats, view = [], ""
                print(f"[ideas] {name}: {str(e)[:150]}")
            fails = 0 if ideas else fails + 1
            print(f"[ideas] {name}{' as ' + role['name'] if role else ''}: {len(ideas)} new, {len(repeats) + len(twins)} tried before", flush=True)
            done = [("new", i) for i in ideas]
            if sieving:
                with lock:
                    pool.extend(ideas)
                done = sift(last=fails >= 15)
            log_proposals(folder, proposals, lock, done + [(s, {**i, **tag, "view": view}) for s, old in (("repeat", repeats), ("twin", twins)) for i in old])
            for status, i in done:
                if status == "new":
                    todo.put(i)

    def register(idea):
        """Returns the best method at this moment and the idea's entry in the history."""
        with lock:
            number = max((h["id"] for h in history), default=0) + 1       # a run that was killed leaves gaps
            history.append({**idea, "id": number, "search": None, "search_best": best["mean"], "running": True})
            return dict(best), history[-1]

    def settle(idea, entry, now, res, t1, who):
        """The rules for keeping an idea, the same for models and dice. Writes everything down."""
        number, good = entry["id"], [v for v in res["versions"] if v["result"]["ok"]]
        top = max(good, key=lambda v: v["result"]["mean"], default=None)
        h = {**idea, "id": number, "date": dt.datetime.now().isoformat(timespec="seconds"), "looks": len(res["versions"]),
             "search": round(top["result"]["mean"], 5) if top else None, "search_best": round(now["mean"], 5), "fresh": None,
             "accepted": False, "summary": res["summary"], "tokens": res["tokens"], **code_version()}
        if top and top["result"]["mean"] > now["mean"]:
            with lock:
                now = dict(best)                            # it may have changed meanwhile
            h["fresh"] = fresh_test(judge, top["code"], now["code"], number, args.fresh_seeds, args.max_fresh, args.z)
            h["accepted"] = bool(h["fresh"]) and h["fresh"]["diff"] > args.z * h["fresh"]["se"]
        h["minutes"] = round((time.time() - t1) / 60, 1)
        if who == "dice" and halt.is_set():
            return                                          # not finished after Ctrl+C. It comes up again in the next run
        with lock:
            if h["accepted"] and best["code"] != now["code"]:
                h["accepted"] = False                       # somebody else won first: it must be built on the new best
                h["summary"] += " (won against an older best only)"
            if h["accepted"]:
                best.update(code=top["code"], mean=top["result"]["mean"], name=f"idea {number}")
                os.makedirs(os.path.join(KEEP, "accepted"), exist_ok=True)
                for p in (os.path.join(KEEP, "best.py"), os.path.join(KEEP, "accepted", f"idea_{number:03d}.py")):
                    with open(p, "w", encoding="utf-8") as f:
                        f.write(top["code"])
            entry.clear()
            entry.update(h)
            rows.append(h)
            os.makedirs(KEEP, exist_ok=True)
            with open(os.path.join(KEEP, "history.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(h, ensure_ascii=False) + "\n")
            if os.path.isdir(os.path.join(folder, f"idea_{number:03d}")):
                with open(os.path.join(folder, f"idea_{number:03d}", "result.json"), "w", encoding="utf-8") as f:
                    json.dump(h, f, ensure_ascii=False, indent=1)
            info.update(minutes=round((time.time() - t0) / 60, 1), machine=watch.text(),
                        per_hour=sum(r["by"] != "dice" for r in rows) * 3600 / (time.time() - t0))
            summary(folder, sorted(rows, key=lambda r: r["id"]), first, best, info, proposals)
        if who != "dice" or h["fresh"]:
            print(f"[{who}] idea {number}: search {h['search'] or outcome(h)} (best {h['search_best']}), "
                  f"fresh {h['fresh']['diff'] if h['fresh'] else '-'}, {'KEPT' if h['accepted'] else 'not kept'}, {h['minutes']} min", flush=True)

    def worker(w):
        while time_left():
            with lock:
                if args.ideas and given[0] >= args.ideas:
                    return
                given[0] += 1
            idea = None
            while idea is None and time_left():
                try:
                    idea = todo.get(timeout=2)
                except queue.Empty:
                    if not any(t.is_alive() for t in threads_w):
                        return
            if idea is None:
                return
            (now, entry), t1 = register(idea), time.time()
            d = os.path.join(folder, f"idea_{entry['id']:03d}")
            os.makedirs(d)
            print(f"[agent {w}] idea {entry['id']}: {idea['title']}", flush=True)
            try:
                res = build(coder, idea, now, judge, d, args, task, mode)
            except Exception as e:                          # one broken run must not end the night
                res = {"versions": [], "summary": f"run failed: {str(e)[:300]}", "tokens": 0}
            settle(idea, entry, now, res, t1, f"agent {w}")

    def roll():
        for n in itertools.count():
            if not time_left() or stop.is_set() or (not args.agents and args.ideas and n >= args.ideas):
                return
            with lock:
                idea, code = dice({h["change"] for h in history if h["by"] == "dice"})
            if idea is None:
                return
            (now, entry), t1 = register(idea), time.time()
            settle(idea, entry, now, {"versions": [{"code": code, "result": judge.run(code, SEARCH_SEEDS)}], "summary": "", "tokens": 0}, t1, "dice")

    def wait_for(threads, patient=True):
        while any(t.is_alive() for t in threads) and (patient or not halt.is_set()):
            time.sleep(0.2)                                 # short waits, so that Ctrl+C is noticed

    threads_w = [threading.Thread(target=writer, args=(k, n, m), daemon=True) for k, (n, m) in enumerate(writers)]
    workers = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(1, args.agents + 1)]
    control_worker = [threading.Thread(target=roll, daemon=True)] if args.dice else []
    with machine.Watch(every=10, warn_at=92) as watch:
        for t in threads_w + workers + control_worker:
            t.start()
        wait_for(workers)                                   # after Ctrl+C: until the ideas in work are finished
        if workers:
            stop.set()                                      # the dice finish their last setting, but not after Ctrl+C
        wait_for(control_worker, patient=False)
    sandbox.stop_all()
    if args.agents:
        waiting(list(todo.queue) + pool)
    print(f"\n{len(rows)} ideas, {sum(h['accepted'] for h in rows)} kept. {info['machine']}" + (f" Read {os.path.join(folder, 'summary.md')}" if rows else ""))
    if args.roles:
        L = experts(args.out, info.get("per_hour", 0))
        print(f"Experts, all blocks together: {L[2].strip('*')} Read {os.path.join(KEEP, 'experts.md')}" if L else "No idea of the experts was built.")


def final(args):
    """The best method on the 27 locked children, next to the two maps it started from."""
    path = os.path.join(os.path.dirname(KEEP), "locked_log.md")
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else "# Every look at the 27 locked children\n"
    looks = old.count("\n## Look ")
    best = read_best()
    if best["name"] == "vote_links" and not args.force:
        raise SystemExit("Nothing new to test: the best method is still vote_links.")
    mode, _ = sandbox.resolve_mode(args.sandbox, hide=[HERE])
    judge = Judge(os.path.join(args.out, "final"), mode, args.judge_threads, args.judge_timeout)
    seeds = range(301, 321)
    res = {n: judge.run(c, seeds, "locked", lab.SETS, sc) for n, c, sc in (
        ("published map, as in the article", "from movement_lab import classical_map as cluster\n", "all"),
        ("robust_map", "from movement_lab import robust_map as cluster\n", None), ("vote_links", START, None), ("best.py", best["code"], None))}
    bad = [f"{n}: {r['error']}" for n, r in res.items() if not r["ok"]]
    if bad:
        raise SystemExit("\n".join(bad))
    L = [f"\n## Look {looks + 1}: {dt.datetime.now():%Y-%m-%d %H:%M}, step 10, task {TASK}, commit {code_version()['commit']}", "",
         "| Method | " + " | ".join(lab.SETS) + " | Mean |", "|---|" + "---|" * (len(lab.SETS) + 1)]
    L += [f"| {n} | " + " | ".join(f"{r['sets'][s]:.3f}" for s in lab.SETS) + f" | {r['mean']:.3f} |" for n, r in res.items()]
    for n in list(res)[:-1]:
        c = compare(res["best.py"], res[n])
        L.append(f"\nbest.py against {n}: {100 * c['diff']:+.1f} points (standard error {100 * c['se']:.1f}), children better / worse {c['better']} / {c['worse']}")
    code = os.path.join(os.path.dirname(KEEP), "locked_looks", f"look_{looks + 1}.py")       # best.py changes, the look stays
    os.makedirs(os.path.dirname(code), exist_ok=True)
    with open(code, "w", encoding="utf-8", newline="\n") as f:
        f.write(best["code"])
    L.append(f"\nbest.py as it was at this look: [{os.path.basename(code)}](locked_looks/{os.path.basename(code)})")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(old + "\n".join(L) + "\n")
    print("\n".join(L) + f"\n\nWritten to {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="movement_own", help="movement_own: every child compared with itself; movement: as in the article")
    ap.add_argument("--hours", type=float, default=0, help="stop starting new ideas after this time")
    ap.add_argument("--ideas", type=int, default=0, help="stop after this many ideas of the models (with --agents 0: of the dice)")
    ap.add_argument("--agents", type=int, default=3, help="ideas built at the same time (Qwen has 4 slots); 0: only the dice")
    ap.add_argument("--no-dice", dest="dice", action="store_false", help="without the control worker")
    ap.add_argument("--ideas-from", default="nemochonk,coder", help="config sections that write ideas")
    ap.add_argument("--roles", default="", help="experts take turns with the general writer: all, bio, bio:each, math_graphs, bio:name ... (see roles.py)")
    ap.add_argument("--sieve", choices=["auto", "on", "off"], default="auto", help="do not build the third that the raters judge worst; auto: if its check was passed")
    ap.add_argument("--batch", type=int, default=0, help="ideas asked for at a time (default 4, with roles 2)")
    ap.add_argument("--idea-tokens", type=int, default=3500)
    ap.add_argument("--max-steps", type=int, default=14, help="tool calls per idea")
    ap.add_argument("--scores", type=int, default=3, help="looks at the search seeds per idea")
    ap.add_argument("--fresh-seeds", type=int, default=5, help="seeds per step of the second test")
    ap.add_argument("--max-fresh", type=int, default=20, help="a promising idea gets up to so many fresh seeds")
    ap.add_argument("--z", type=float, default=3, help="standard errors an idea must win by on fresh seeds")
    ap.add_argument("--timeout", type=int, default=120, help="seconds per script of the agent")
    ap.add_argument("--judge-timeout", type=int, default=600)
    ap.add_argument("--judge-threads", type=int, default=max(2, (os.cpu_count() or 4) // 4), help="processes per look")
    ap.add_argument("--max-context", type=int, default=60000)
    ap.add_argument("--sandbox", choices=["auto", "bwrap", "none"], default="auto")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "improve"))
    ap.add_argument("--final", action="store_true", help="score the best method on the locked children")
    ap.add_argument("--force", action="store_true", help="with --final: also if nothing is new")
    args = ap.parse_args()
    if args.task != TASK:
        setup(args.task)
    if args.final:
        return final(args)
    if not args.hours and not args.ideas:
        raise SystemExit("Say how long: --hours 8 or --ideas 2")
    improve(args)


if __name__ == "__main__":
    main()
