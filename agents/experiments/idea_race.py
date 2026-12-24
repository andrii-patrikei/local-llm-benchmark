"""A local model has the ideas: the race of Haiku, Sonnet and Opus (cloud_ideas/report.md) once more, on the PC.

20 ideas from the same start, with the same prompts in the same order of roles, the same scorer, fresh seeds and rules. One model
writes the ideas and builds them, one after the other, like the cloud models.

It may think before it writes. In step 10 Qwen writes its ideas without thinking, because that saves time. The cloud models could
think. So nobody knows yet how much of the distance (Opus 5 real gains in 8 ideas, Qwen 2 in 90) comes from that alone.

  python experiments/idea_race.py "Qwen4-35B-A3B, thinking"      # the model that runs on port 8081, one to two hours
  python experiments/idea_race.py "Muse Glimmer 1.5 30B"         # later the same with another model on that port

Ctrl+C ends it, the same line goes on where it stopped. Results: cloud_ideas/models/<name>/ and cloud_ideas/comparison.md.

Rule fixed on Dec 23, before the first run: 3 or more real gains in 20 ideas are clearly better than 2 in 90 (p = 0.04, Fisher's
exact test). 0, 1 or 2 are not.
"""
import argparse
import datetime as dt
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS]
from tools.export_runs import clean  # noqa: E402

DATA, RUNS = os.path.join(HERE, "cloud_ideas"), os.path.join(AGENTS, "runs")
CODE = "5a6632e"                                          # right before the third block of Dec 22: code, prompts, findings and history of that moment
ORDER = ["bio_neuroscientist", "phys_matter", "general", "lit_translator", "arch_engineer", "general", "math_dynamics", "math_geometry", "lit_narrators",
         "phys_measurement", "general", "arch_centres", "general", "bio_complexity", "lit_metaphor", "phys_statistical", "general", "arch_city", "math_robust",
         "bio_movement", "general"]                       # the roles of that block. The cloud models got the first ten
RULES = {"max_steps": 14, "scores": 3, "timeout": 120, "max_context": 60000, "fresh_seeds": 5, "max_fresh": 20, "z": 3}      # as in step 10
IDEA_TOKENS = 24576                                       # for one answer of the idea writer, its thinking included


def old_code():
    """The agents folder of that moment, unpacked into runs/. Nothing of the later results is in it."""
    folder = os.path.join(RUNS, f"race_{CODE}")
    if not os.path.exists(os.path.join(folder, "agents", "step10_improve.py")):
        r = subprocess.run(["git", "-C", os.path.dirname(AGENTS), "archive", "--format=tar", f"{CODE}:agents"], capture_output=True)
        if r.returncode:
            raise SystemExit(f"Cannot read commit {CODE}: {r.stderr.decode()[:300]}\nIn a shallow clone: git fetch --unshallow")
        new = os.path.join(folder, "new")
        shutil.rmtree(new, ignore_errors=True)
        with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
            t.extractall(new, filter="data")
        os.replace(new, os.path.join(folder, "agents"))
        shutil.copy(os.path.join(AGENTS, "som_core.c"), os.path.join(folder, "agents"))        # the faster one, the same maps to the last bit
    return os.path.join(folder, "agents")


def read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def add(path, rows):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def real(h):
    """Better on the search seeds, and again on fresh seeds by more than two standard errors."""
    return bool(h["fresh"]) and h["fresh"]["diff"] > 2 * h["fresh"]["se"]


class Race:
    """The loop of step 10 with one model that does everything. All rules are functions of step10_improve.py (s10)."""

    def __init__(self, name, out, work, model, judge, mode, s10, roles, task, start):
        self.name, self.out, self.work, self.model, self.judge, self.mode, self.s10, self.task = name, out, work, model, judge, mode, s10, task
        self.start, self.roles, self.args = start, roles.load(), argparse.Namespace(**RULES, data=s10.write_data(work))
        self.before = read(os.path.join(s10.HERE, "results", "improve_own", "history.jsonl"))                # what had been tried before the race
        self.first = max(h["id"] for h in self.before) + 1                                                   # the numbers give the fresh seeds: the same for all models
        self.props, self.done = read(os.path.join(out, "proposals.jsonl")), read(os.path.join(out, "history.jsonl"))

    def best(self):
        """The best method so far, with its score on the search seeds."""
        kept = [h["id"] for h in self.done if h["accepted"]]
        with open(os.path.join(self.out, f"idea_{kept[-1]}", "kept.py") if kept else self.start, encoding="utf-8") as f:
            code = f.read()
        return {"code": code, "name": f"idea {kept[-1]}" if kept else "start", "mean": self.judge.run(code, self.s10.SEARCH_SEEDS)["mean"]}

    def waiting(self):
        built = {(h["title"], h["change"]) for h in self.done}
        return [p for p in self.props if p["status"] == "new" and (p["title"], p["change"]) not in built]

    def gone(self, error):
        """Ends the program if the server does not answer any more."""
        if "error" in self.model.server_info():
            raise SystemExit(f"\nThe model does not answer any more: {str(error)[:200]}\nWhat is finished is saved. Start the model again, then the same line.")

    def write_ideas(self):
        """One call of the idea writer: two ideas, with the prompt that all other models got."""
        call, now, said = max((p["call"] for p in self.props), default=0) + 1, self.best(), []
        role = self.roles[ORDER[(call - 1) % len(ORDER)]]
        seen, new, old, view = [h for h in self.before + self.done if h["by"] != "dice" or h.get("accepted")], [], [], ""

        class Listen:                                     # keeps the thinking of the model
            def chat(_, *a, **k):
                said.append(self.model.chat(*a, **k))
                return said[-1]
        for _ in range(3):
            try:
                new, again, view = self.s10.propose(Listen(), 2, self.task, now["code"], now["mean"], seen, IDEA_TOKENS, role)
                old += again
            except RuntimeError as e:
                self.gone(e)
            if new:
                break
        tokens, minutes = sum(r["completion_tokens"] for r in said), round(sum(r["seconds"] for r in said) / 60, 1)
        write(os.path.join(self.out, "writer", f"call_{call:02d}.md"), f"# Call {call} as {role['name']}, {tokens} tokens\n" + "".join(
            f"\n## Thinking\n\n{clean(r.get('thinking') or '(none)')}\n\n## Answer\n\n{clean(r['answer'])}\n" for r in said))
        rows = [("new", i) for i in new[:2]] + [("repeat", i) for i in old] or [("nothing", {"title": "", "change": "", "why": ""})]
        rows = [{"task": self.s10.TASK, "call": call, "status": status, **i, "by": "local", "team": role["group"], "role": role["name"], "view": view, "minutes": minutes, "tokens": tokens}
                for status, i in rows]
        add(os.path.join(self.out, "proposals.jsonl"), rows)
        self.props += rows
        print(f"[ideas] call {call} as {role['name']}: {len(new[:2])} new, {len(old)} tried before, {tokens} tokens, {minutes} minutes", flush=True)
        if [p["status"] for p in self.props[-5:]] == ["nothing"] * 5:
            raise SystemExit(f"Five calls in a row without a usable idea. Look into {self.out}/writer")

    def build(self, idea):
        """Builds one idea, tests it and decides, as step 10 does."""
        s10, t0, n, now = self.s10, time.time(), self.first + len(self.done), self.best()
        idea = {k: idea[k] for k in idea if k not in ("task", "call", "status", "view", "minutes", "tokens")}
        folder, keep = os.path.join(self.work, f"idea_{n}"), os.path.join(self.out, f"idea_{n}")
        for f in (folder, keep):                          # a build that was stopped starts again
            shutil.rmtree(f, ignore_errors=True)
        os.makedirs(folder)
        try:
            res = s10.build(self.model, idea, now, self.judge, folder, self.args, self.task, self.mode)
        except RuntimeError as e:                         # the server refused an answer three times: no score, as in step 10
            self.gone(e)
            res = {"versions": [], "summary": f"run failed: {str(e)[:300]}", "tokens": 0}
        top = max((v for v in res["versions"] if v["result"]["ok"]), key=lambda v: v["result"]["mean"], default=None)
        fresh = s10.fresh_test(self.judge, top["code"], now["code"], n, RULES["fresh_seeds"], RULES["max_fresh"], RULES["z"]) if top and top["result"]["mean"] > now["mean"] else None
        h = {**idea, "id": n, "date": dt.datetime.now().isoformat(timespec="seconds"), "looks": len(res["versions"]), "search": round(top["result"]["mean"], 5) if top else None,
             "search_best": round(now["mean"], 5), "fresh": fresh, "accepted": bool(fresh) and fresh["diff"] > RULES["z"] * fresh["se"], "summary": clean(res["summary"]),
             "tokens": res["tokens"], "minutes": round((time.time() - t0) / 60, 1), "commit": CODE}
        for f in ["transcript.md", *(os.path.basename(p) for p in glob.glob(os.path.join(folder, "cluster_*.py")))]:
            with open(os.path.join(folder, f), encoding="utf-8") as text:
                write(os.path.join(keep, f), clean(text.read()))
        if h["accepted"]:
            write(os.path.join(keep, "kept.py"), top["code"])
        add(os.path.join(self.out, "history.jsonl"), [h])
        self.done.append(h)
        print(f"[idea {len(self.done)}] {h['title']}: " + ("no score" if h["search"] is None else f"{100 * (h['search'] - h['search_best']):+.2f}")
              + (f", on fresh seeds {100 * fresh['diff']:+.2f} (standard error {100 * fresh['se']:.2f}){', KEPT' if h['accepted'] else ', a real gain' if real(h) else ''}" if fresh else "")
              + f", {h['minutes']} minutes", flush=True)

    def summary(self, machine):
        kept, minutes = [h["search"] for h in self.done if h["accepted"]], sum(h["minutes"] for h in self.done) + sum({p["call"]: p["minutes"] for p in self.props}.values())
        self.s10.summary(self.out, self.done, {"mean": self.done[0]["search_best"]}, {"mean": kept[-1] if kept else self.done[0]["search_best"]},
                         {"minutes": round(minutes, 1), "per_hour": 60 * len(self.done) / max(minutes, 0.1), "agents": 1, "ideas_from": self.name, "machine": machine},
                         [p for p in self.props if p["status"] != "nothing"])


def verdict(name, done):
    k, n = sum(real(h) for h in done), len(done)
    return (f"{name}: {k} real gains in {n} ideas, {sum(h['accepted'] for h in done)} kept.\n"
            "To compare: Opus 5 in 8, Sonnet 2 in 20, Haiku 0 in 20, Qwen without thinking 2 in 90.\n"
            + ("" if n != 20 else "By the rule: clearly better than Qwen without thinking.\n" if k >= 3 else "By the rule: not clearly better than Qwen without thinking.\n"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name", help='how the model is called in the tables, for example "Muse Glimmer 1.5 30B"')
    ap.add_argument("--ideas", type=int, default=20)
    ap.add_argument("--sandbox", choices=["auto", "bwrap", "none"], default="auto")
    ap.add_argument("--judge-threads", type=int, default=max(2, (os.cpu_count() or 4) // 2))
    args = ap.parse_args()
    os.environ.setdefault("AGENTS_CONFIG", os.path.join(AGENTS, "config.json"))
    old = old_code()
    sys.path[:] = [old, *(p for p in sys.path if os.path.abspath(p or ".") not in (HERE, AGENTS))]              # from here on every import comes from the old state
    import machine
    import roles
    import sandbox
    import step10_improve as s10
    from llm import load_config
    from step6_ideas import make_model
    from tasks import load_task
    slug = re.sub(r"[^a-z0-9]+", "_", args.name.lower()).strip("_")
    out, work = os.path.join(DATA, "models", slug), os.path.join(RUNS, "idea_race", slug)
    mode, note = sandbox.resolve_mode(args.sandbox)
    show = sandbox._paths_to_show                         # the scripts see their own folder only, no labels and no earlier programs
    sandbox._paths_to_show = lambda: [p for p in show() if p != os.path.realpath(old)]
    model = make_model(load_config(), "coder", None)      # None: thinks if the server says so, for ideas and for building
    server = model.server_info()
    if "error" in server:
        raise SystemExit("No model answers (port 8081). Start one, for example with ~/LLMs/servers/start_qwen.sh")
    card, now = os.path.join(out, "model.json"), {"name": args.name, "file": os.path.basename(str(server.get("model_path"))), "engine": server.get("build_info")}
    if os.path.exists(card):
        with open(card, encoding="utf-8") as f:
            was = json.load(f)
        if was["file"] != now["file"]:
            raise SystemExit(f"\"{args.name}\" was started with {was['file']}, but {now['file']} is running. Give it another name.")
    elif os.path.isdir(out):
        raise SystemExit(f"{out} belongs to another run. Give it another name.")
    else:
        write(card, json.dumps(now, indent=1) + "\n")
    os.makedirs(work, exist_ok=True)
    shutil.rmtree(os.path.join(work, "judge"), ignore_errors=True)                              # left over if the last run was stopped
    race = Race(args.name, out, work, model, s10.Judge(os.path.join(work, "judge"), mode, args.judge_threads, 900), mode, s10, roles, load_task(s10.TASK),
                os.path.join(DATA, "programs", "start.py"))
    print(f"[model] {now['file']}\n[sandbox] {note}\n{len(race.done)} of {args.ideas} ideas done", flush=True)
    try:
        with machine.Watch(every=10, warn_at=92) as watch:
            while len(race.done) < args.ideas:
                todo = race.waiting()
                if not todo:
                    race.write_ideas()
                    continue
                race.build(todo[0])
                race.summary(watch.text())
    except KeyboardInterrupt:
        print("\nStopped. What is finished is saved, the same line goes on from here.", flush=True)
        sandbox.stop_all()
        os._exit(130)
    subprocess.run([sys.executable, os.path.join(DATA, "compare.py"), "--quiet"], check=True)
    print("\n" + verdict(args.name, race.done) + "All models side by side: experiments/cloud_ideas/comparison.md\n"
          "Save it: git add experiments && git commit -m 'Idea race' && git pull --rebase && git push")


if __name__ == "__main__":
    main()
