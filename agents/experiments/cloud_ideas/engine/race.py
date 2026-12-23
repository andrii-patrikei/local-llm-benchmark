"""The loop of step 10 with a cloud model in the place of Qwen. Plain code runs everything, the model only answers.

One model plays both parts, idea writer and builder. It gets exactly the prompts that Qwen got in the
third block (made by the same functions of step10_improve.py, commit 5a6632e), in the same order of roles,
from the same start: the best method and the history right before that block. The judge, the three looks per
idea, the 14 tool calls, the fresh seeds and the rule for keeping an idea are the same code too.

  loop next                       what to do now: write two ideas, or build the next one
  loop ideas FILE                 hands in the ideas (JSON)
  loop run FILE "purpose"         runs a script in the folder of the idea          (tool run_python)
  loop read NAME                  shows a file of that folder                      (tool read_file)
  loop score FILE "note"          the fixed scorer, three times per idea           (tool score)
  loop finish "summary"           ends the work on the idea                        (tool finish)
  loop wait                       goes on waiting for a command that takes long
"""
import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOOP = os.path.join(ROOT, "loop", "agents")
sys.path.insert(0, LOOP)

ORDER = ["bio_neuroscientist", "phys_matter", "general", "lit_translator", "arch_engineer", "general", "math_dynamics", "math_geometry", "lit_narrators",
         "phys_measurement", "general", "arch_centres", "general", "bio_complexity", "lit_metaphor", "phys_statistical", "general", "arch_city", "math_robust",
         "bio_movement", "general", "lit_translator", "general", "bio_ethologist", "math_graphs", "arch_engineer", "general", "phys_matter", "bio_evolution",
         "phys_measurement"]                                     # as in block 3
STEPS, LOOKS, TIMEOUT = 14, 3, 120


# waiting for a long command --------------------------------------------------------------
def cli(home, argv):
    """Starts the command in the background and waits for it, at most nine minutes at a time."""
    job, out, done = (os.path.join(home, "job." + e) for e in ("json", "out", "done"))
    running = os.path.exists(job) and not os.path.exists(done)
    if argv[0] != "wait":
        if running and alive(json.load(open(job))["pid"]):
            print("Your last command is still running. Use: loop wait")
            return
        for f in (out, done):
            if os.path.exists(f):
                os.remove(f)
        with open(out, "w") as f:
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), home, "--do", *argv], stdout=f, stderr=subprocess.STDOUT, start_new_session=True, cwd=os.getcwd())
        json.dump({"pid": p.pid, "argv": argv}, open(job, "w"))
    pid, end = json.load(open(job))["pid"], time.time() + 540
    while not os.path.exists(done) and time.time() < end:
        if not alive(pid):
            time.sleep(1)
            if not os.path.exists(done):
                print(open(out).read()[-3000:] + "\n[loop] The command stopped without a result. Run it again.")
                return
        time.sleep(0.3)
    if os.path.exists(done):
        print(open(out).read().rstrip())
    else:
        print("Still running (the processor is shared). Use: loop wait")


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@contextlib.contextmanager
def cpu(cores):
    """Two cores for everybody: first come, first served."""
    held, queue = [], open(os.path.join(ROOT, "engine", "queue.lock"), "w")
    fcntl.flock(queue, fcntl.LOCK_EX)
    files = [open(os.path.join(ROOT, "engine", f"core{k}.lock"), "w") for k in (0, 1)]
    while len(held) < cores:
        for f in files:
            if f not in held and len(held) < cores:
                with contextlib.suppress(BlockingIOError):
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held.append(f)
        if len(held) < cores:
            time.sleep(0.2)
    queue.close()
    try:
        yield
    finally:
        for f in files:
            f.close()


# the loop ------------------------------------------------------------------------------------
class Stop(Exception):
    pass


class Model:
    """Stands where the server of Qwen stood: shows the prompt, or gives back an answer that is already there."""

    def __init__(self, answer=None):
        self.answer, self.seen = answer, None

    def chat(self, system, user, max_tokens=0):
        self.seen = (system, user)
        if self.answer is None:
            raise Stop
        return {"answer": self.answer}

    def chat_tools(self, messages, tools):
        self.seen = messages
        raise Stop


def make_judge(s, home):
    class DiskJudge(s.Judge):
        """The same judge; results are kept on disk, and only two processes run at a time."""

        def run(self, code, seeds, part="dev", sets=None, scale=None):
            used = tuple(sets or self.sets or s.SEARCH_SETS)
            key = hashlib.sha256(json.dumps([code, list(seeds), part, used, scale]).encode()).hexdigest()[:24]
            path = os.path.join(ROOT, "engine", "cache", key + ".json")
            if os.path.exists(path):
                with open(path) as f:
                    return json.load(f)
            with cpu(1):                                          # one core each, so a slow method does not stop everybody
                r = super().run(code, seeds, part, sets, scale)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + f".{os.getpid()}", "w") as f:
                json.dump(r, f)
            os.replace(path + f".{os.getpid()}", path)
            return r
    return DiskJudge(os.path.join(home, "judge", str(os.getpid())), "none", 1, 3600)


class Loop:
    def __init__(self, home, calls):
        import roles
        import step10_improve as s
        from tasks import load_task
        self.s, self.home = s, home
        s.KEEP = os.path.join(home, "keep")
        self.path = os.path.join(home, "state.json")
        if not os.path.exists(self.path):
            os.makedirs(s.KEEP, exist_ok=True)
            for f in ("history.jsonl", "best.py"):
                shutil.copy(os.path.join(LOOP, "results", "improve_own", f), s.KEEP)
            s.write_data(home)
            self.state = {"calls": 0, "limit": calls, "queue": [], "current": None, "asked": False}
            self.save()
        with open(self.path) as f:
            self.state = json.load(f)
        self.task, self.roles, self.judge = load_task(s.TASK), roles.load(), make_judge(s, home)
        self.plain, fast = s.lab_files, os.path.join(ROOT, "engine", "fastlab")      # for the judge: the same k-means, compiled (since 19:58; every bit the same)
        s.lab_files = lambda: [os.path.join(fast, os.path.basename(f)) if f.endswith("movement_lab.py") else f for f in self.plain()] + [os.path.join(fast, "fast_kmeans.so")]

    def save(self):
        with open(self.path + ".new", "w") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=1)
        os.replace(self.path + ".new", self.path)

    def note(self, **row):
        with open(os.path.join(self.home, "log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), **row}, ensure_ascii=False) + "\n")

    def folder(self):
        return self.state["current"]["folder"]

    # writer
    def ask(self, answer=None):
        s, code = self.s, self.s.read_best()["code"]
        mean = self.judge.run(code, s.SEARCH_SEEDS)["mean"]
        seen = [h for h in s.read_history() if h["by"] != "dice" or h.get("accepted")]
        role = self.roles[ORDER[self.state["calls"] % len(ORDER)]]
        m = Model(answer)
        try:
            return role, m, s.propose(m, 2, self.task, code, mean, seen, 3500, role)
        except Stop:
            return role, m, None

    def next(self):
        c = self.state["current"]
        if c:
            print(f"You are still building idea {c['id']} in {c['folder']}. Tool calls used: {c['used']} of {STEPS}, looks: {len(c['versions'])} of {LOOKS}. End it with: loop finish \"summary\"")
            return
        if self.state["queue"]:
            return self.start()
        if self.state["calls"] >= self.state["limit"]:
            print("ALL DONE. There is nothing left to do. Write your final message.")
            return
        if self.state["calls"] >= self.state.get("pause_at", 10 ** 9):
            print("THIS SESSION IS OVER. Write your final message. Somebody else goes on from here.")
            return
        _, m, _ = self.ask()
        self.state["asked"] = True
        self.save()
        print(f"NOW YOU ARE THE IDEA WRITER (call {self.state['calls'] + 1} of {self.state['limit']}).\n\n{m.seen[0]}\n\n=== THE TASK ===\n\n{m.seen[1]}\n\n"
              f"=== HOW TO ANSWER ===\nWrite the JSON object into the file {self.home}/ideas.json and then run: loop ideas {self.home}/ideas.json")

    def ideas(self, file):
        if self.state["queue"] or self.state["current"]:
            print("There are still ideas to build. Use: loop next")
            return
        with open(file, encoding="utf-8") as f:
            answer = f.read()
        role, m, r = self.ask(answer)
        new, old, view = r
        if not new and not old:
            print("No ideas were found in this file. It must be the JSON object that was asked for. Correct it and hand it in again.")
            return
        rows = [("new", {**i, "by": "cloud", "team": role["group"], "role": role["name"]}) for i in new] + [("repeat", {**i, "by": "cloud", "team": role["group"], "role": role["name"]}) for i in old]
        with open(os.path.join(self.home, "proposals.jsonl"), "a", encoding="utf-8") as f:
            for status, i in rows:
                f.write(json.dumps({"task": self.s.TASK, "call": self.state["calls"] + 1, "status": status, **i, "view": view}, ensure_ascii=False) + "\n")
        self.state["queue"] = [i for status, i in rows if status == "new"][:2]
        self.state["calls"] += 1
        self.save()
        self.note(what="ideas", call=self.state["calls"], new=len(new), repeats=len(old))
        print(f"{len(new)} new, {len(old)} nearly the same as an earlier one (not built). Go on with: loop next")

    # builder
    def start(self):
        s, idea = self.s, self.state["queue"].pop(0)
        if "base" in idea:                                           # second test: ideas of another model, each on the method that it was made for
            with open(os.path.join(s.KEEP, "best.py"), "w", encoding="utf-8") as f:
                f.write(idea.pop("base"))
        number = max((h["id"] for h in s.read_history()), default=0) + 1
        d = os.path.join(self.home, f"idea_{number:03d}")
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        best = s.read_best()
        m, args = Model(), argparse.Namespace(timeout=TIMEOUT, max_steps=STEPS, scores=LOOKS, max_context=10 ** 9, data=os.path.join(self.home, "movement_dev.npz"))
        s.lab_files = self.plain                                     # the folder of the idea gets the lab as it is
        with contextlib.suppress(Stop):
            s.build(m, idea, best, self.judge, d, args, self.task, "none")
        self.state["current"] = {"idea": idea, "id": number, "folder": d, "used": 0, "scripts": 0, "versions": [], "started": time.time(), "search_best": self.judge.run(best["code"], s.SEARCH_SEEDS)["mean"]}
        self.save()
        self.note(what="start", id=number, title=idea["title"])
        print(f"NOW YOU ARE THE PROGRAMMER.\n\n{m.seen[0]['content']}\n\n=== THE TASK ===\n\n{m.seen[1]['content']}\n\n=== YOUR TOOLS ===\nThe working folder of this idea is {d}. Write your files there (any names), then:\n"
              f"- run_python: loop run {d}/FILE.py \"what this run checks\"\n- read_file: loop read movement_lab.py (or best.py)\n"
              f"- score: loop score {d}/FILE.py \"what is new in this version\"\n- finish: loop finish \"what you built, what the scores say, the most likely reason\"\n"
              f"Each of these four counts as one of your {STEPS} tool calls. Run scripts only through loop run.")

    def counted(self):
        c = self.state["current"]
        if not c:
            print("You are not building an idea now. Use: loop next")
            return None
        if c["used"] >= STEPS:
            print("Limit reached. Call finish now.")
            return None
        c["used"] += 1
        self.save()
        return c

    def log(self, title, code, text):
        with open(os.path.join(self.folder(), "transcript.md"), "a", encoding="utf-8") as f:
            f.write(f"## {title}\n\n" + (f"```python\n{code}\n```\n\n" if code else "") + f"```\n{text}\n```\n\n")

    def run(self, file, purpose=""):
        c = self.counted()
        if not c:
            return
        from step5_agent import Toolbox, cut
        with open(file, encoding="utf-8") as f:
            code = f.read()
        box = Toolbox(c["folder"], TIMEOUT, sandbox_mode="none", threads=1)
        box.n_scripts = c["scripts"]
        c["scripts"] += 1
        self.save()
        os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        with cpu(1):
            text, info = box.call("run_python", json.dumps({"code": code, "purpose": purpose}))
        self.log(f"run_python {purpose}", code, cut(text))
        self.note(what="run", id=c["id"], exit=info.get("exit_code"), seconds=info.get("seconds"))
        print(text + f"\n[{STEPS - c['used']} tool calls left]")

    def read(self, name):
        c = self.counted()
        if not c:
            return
        from step5_agent import Toolbox
        text = Toolbox(c["folder"], TIMEOUT).call("read_file", json.dumps({"name": name}))[0]
        self.log(f"read_file {name}", "", f"({len(text)} characters)")
        print(text + f"\n[{STEPS - c['used']} tool calls left]")

    def score(self, file, note=""):
        c = self.counted()
        if not c:
            return
        s = self.s
        with open(file, encoding="utf-8") as f:
            code = f.read()
        base = self.judge.run(s.read_best()["code"], s.SEARCH_SEEDS)
        text = s.score_text(self.judge, {"code": code, "note": note}, base, c["versions"], LOOKS, c["folder"])
        self.save()
        self.log(f"score {note}", code, text)
        self.note(what="score", id=c["id"], look=len(c["versions"]), text=text.split("\n")[0])
        print(text + f"\n[{STEPS - c['used']} tool calls left]")

    def finish(self, summary=""):
        """The rules for keeping an idea, as in step 10 (settle)."""
        c, s = self.state["current"], self.s
        if not c:
            print("You are not building an idea now. Use: loop next")
            return
        now = {**s.read_best(), "mean": c["search_best"]}
        good = [v for v in c["versions"] if v["result"]["ok"]]
        top = max(good, key=lambda v: v["result"]["mean"], default=None)
        h = {**c["idea"], "id": c["id"], "date": dt.datetime.now().isoformat(timespec="seconds"), "looks": len(c["versions"]), "search": round(top["result"]["mean"], 5) if top else None,
             "search_best": round(now["mean"], 5), "fresh": None, "accepted": False, "summary": summary, "steps": c["used"]}
        if top and top["result"]["mean"] > now["mean"]:
            for k in range(0, 20, 5):                                # the same test, but new and old method at the same time
                seeds = range(1000 + 100 * c["id"] + k, 1000 + 100 * c["id"] + k + 5)
                with ThreadPoolExecutor(2) as pool:
                    list(pool.map(lambda code: self.judge.run(code, seeds, sets=self.s.lab.SETS), (now["code"], top["code"])))
                h["fresh"] = s.fresh_test(self.judge, top["code"], now["code"], c["id"], 5, k + 5, 3)     # reads what was just computed
                if not h["fresh"] or h["fresh"]["seeds"][1] < seeds[-1] or not h["fresh"]["se"] < h["fresh"]["diff"] <= 3 * h["fresh"]["se"]:
                    break
            h["accepted"] = bool(h["fresh"]) and h["fresh"]["diff"] > 3 * h["fresh"]["se"]
        h["minutes"] = round((time.time() - c["started"]) / 60, 1)
        if h["accepted"]:
            os.makedirs(os.path.join(s.KEEP, "accepted"), exist_ok=True)
            for p in (os.path.join(s.KEEP, "best.py"), os.path.join(s.KEEP, "accepted", f"idea_{c['id']:03d}.py")):
                with open(p, "w", encoding="utf-8") as f:
                    f.write(top["code"])
        with open(os.path.join(s.KEEP, "history.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
        self.log("Summary", "", summary)
        self.state["current"] = None
        self.save()
        shutil.rmtree(os.path.join(self.home, "judge"), ignore_errors=True)
        self.note(what="finish", id=h["id"], title=h["title"], search=h["search"], best=h["search_best"], fresh=h["fresh"], accepted=h["accepted"])
        print("Done. Go on with: loop next")


def main():
    home, argv = os.path.abspath(sys.argv[1]), sys.argv[2:]
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return
    if argv[0] != "--do":
        return cli(home, argv)
    cmd, args = argv[1], argv[2:]
    if cmd == "session":                                          # for the person who runs the comparison: this many calls more
        loop = Loop(home, int(os.environ.get("RACE_CALLS", "10")))
        loop.state["pause_at"] = loop.state["calls"] + int(args[0])
        loop.save()
        print(f"{home}: calls {loop.state['calls']}, pause at {loop.state['pause_at']} of {loop.state['limit']}")
        return
    try:
        if cmd not in ("next", "ideas", "run", "read", "score", "finish"):
            print(f"Unknown command: {cmd}\n{__doc__}")
        else:
            files = [os.path.abspath(a) if cmd in ("ideas", "run", "score") and k == 0 else a for k, a in enumerate(args)]
            os.chdir(LOOP)
            getattr(Loop(home, int(os.environ.get("RACE_CALLS", "10"))), cmd)(*files)
    except (TypeError, OSError, ValueError) as e:
        print(f"[loop] {type(e).__name__}: {e}")
    finally:
        sys.stdout.flush()
        open(os.path.join(home, "job.done"), "w").close()


if __name__ == "__main__":
    main()
