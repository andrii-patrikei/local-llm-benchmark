"""The PC on the phone: type a prompt, and the PC writes the program, runs it and shows what came out.

  bash phone.sh                      # on the PC, in the folder agents. It prints the address for the phone

What happens with a prompt:
  1. The model that you picked is loaded, the one before leaves the graphics card (models.json: one line for each model).
  2. The model writes the program in its own folder, runs it, looks at its pictures and repairs it (builder.py).
  3. Plain code runs the finished program again in an empty folder. Only what comes out there is shown as the result.

The buttons for the tests start the evals of this repository with the model that you picked.

Who can use it: the program listens only on this PC. `tailscale serve` hands it on to your other devices and says who is asking, and only
the owner of this PC gets an answer. Nothing is open to the internet. What a model has written runs in the sandbox (sandbox.py).

The page uses a small API, other programs can use it too:
  curl localhost:8090/api/jobs -H 'X-Phone: 1' -d '{"text": "Draw a sine curve", "models": ["muse"]}'
  curl localhost:8090/api/state
"""
import argparse
import collections
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS]
import machine  # noqa: E402
import sandbox  # noqa: E402
from builder import LLM_TOOLS, Workshop, build  # noqa: E402
from llm import Model, load_config  # noqa: E402
from step5_agent import code_version, cut  # noqa: E402

sys.path.append(LLM_TOOLS)                                                     # the sandbox shows this folder to the programs
RUNS, PROMPT = os.path.join(AGENTS, "runs", "phone"), os.path.join(AGENTS, "prompts", "builder_free_v2.md")
PORT, IDLE, LOADING = 8090, 30 * 60, 60 * 60                                   # seconds until an unused model leaves the card, and for loading (the first time it downloads)
STEPS, CONTEXT, TOKENS = 40, 60000, 24576                                      # limits for one program: tool calls, context, tokens of one answer
SMALL = {"timeout": 300, "ram_gb": 4, "threads": 8}                            # limits for one command
BIG = {"timeout": 3600, "ram_gb": 16, "threads": 16}                           # ... and for the last run of a big job
CODE = (".py", ".r", ".jl", ".cpp", ".cc", ".c", ".h", ".hpp", ".sh", ".rs", ".go", ".js", ".ts")
TEXT = (".txt", ".csv", ".json", ".md", ".log", ".tsv", ".yaml", ".toml")
PICTURES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp", ".svg": "image/svg+xml"}
ACTIVE = ("waiting", "loading", "working", "checking")
LETTER = {"write_file": "w", "edit_file": "w", "run": "r", "view_image": "l"}   # one letter for each step, the page draws a band for it


class Stopped(Exception):
    """Somebody pressed Stop."""


class Trouble(Exception):
    """Something went wrong that the person can understand and repair. The text is shown on the phone."""


def write_json(path, value):
    with open(path + ".new", "w", encoding="utf-8") as f:
        json.dump(value, f, indent=1, ensure_ascii=False)
    os.replace(path + ".new", path)


def end_of(path, characters=1500):
    """The last part of a text file."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 4 * characters))
            return f.read().decode("utf-8", "replace")[-characters:].strip()
    except OSError:
        return ""


def download(log):
    """How far curl is with a model file, in percent. None if nothing is being downloaded."""
    text = end_of(log, 2000)
    if "\nengine:" in text or "Downloading" not in end_of(log, 10 ** 6):
        return None
    found = re.match(r"\s*(\d{1,3})\s+[\d.]+[kMGT]?\s", re.split(r"[\r\n]", text)[-1])
    return int(found.group(1)) if found else 0


def ram_free():
    """GB of memory that programs can still get. Linux only."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            return next(int(x.split()[1]) for x in f if x.startswith("MemAvailable")) / 1024 ** 2
    except (OSError, StopIteration):
        return None


def card():
    """The graphics card: memory in use, all memory (GB), temperature. None without an NVIDIA card."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        used, total, heat = (float(x) for x in out.strip().splitlines()[0].split(","))
        return {"used": round(used / 1024, 1), "total": round(total / 1024, 1), "heat": heat}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def answering(url, key):
    """The name of the model that answers at this address. "" if there is none, "loading" while it loads."""
    base = url.rstrip("/").removesuffix("/v1")
    try:
        with urllib.request.urlopen(base + "/health", timeout=5):
            pass
        ask = urllib.request.Request(base + "/v1/models", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(ask, timeout=5) as r:
            return str(json.load(r)["data"][0]["id"])
    except urllib.error.HTTPError as e:
        return "loading" if e.code == 503 else "a server that does not know our key"
    except (OSError, ValueError, KeyError, IndexError):
        return ""


def tailnet():
    """(name of this PC in the private network, login of its owner). (None, None) without Tailscale."""
    try:
        s = json.loads(subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=10).stdout)
        return s["Self"]["DNSName"].rstrip(".").lower(), s["User"][str(s["Self"]["UserID"])]["LoginName"]
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
        return None, None


def program_files(folder, written=()):
    """The files that make up a program: everything with the ending of a language, and what the model wrote itself with write_file.
    Results that a program has made do not count, and neither do links."""
    out = []
    for d, dirs, names in os.walk(folder):
        dirs[:] = [x for x in dirs if not x.startswith((".", "__")) and x != "tmp"]
        for n in names:
            p = os.path.join(d, n)
            name = os.path.relpath(p, folder)
            if not os.path.islink(p) and os.path.getsize(p) < 2_000_000 and (n.lower().endswith(CODE) or name in written):
                out.append(name)
    return sorted(out)


def copy_files(names, source, target):
    for n in names:
        os.makedirs(os.path.dirname(os.path.join(target, n)), exist_ok=True)
        shutil.copyfile(os.path.join(source, n), os.path.join(target, n), follow_symlinks=False)


def stop_scripts(folder):
    """Ends the commands that run in this folder at the moment."""
    for p in list(sandbox.RUNNING):
        try:
            if os.path.realpath(f"/proc/{p.pid}/cwd").startswith(os.path.realpath(folder) + os.sep):
                sandbox.kill(p)
        except OSError:
            pass


class Shop(Workshop):
    """The tools of the builder. Every step is noted for the page, and Stop ends the work at once."""

    def __init__(self, folder, mode, stop, step, **limits):
        super().__init__(folder, mode, **limits)
        self.stop, self.step, self.written, self.last = stop, step, set(), time.time()

    def call(self, name, arguments_text):
        if self.stop.is_set():
            raise Stopped
        start, failed = time.time(), self.count["failed_runs"]
        answer = super().call(name, arguments_text)
        if self.stop.is_set():
            raise Stopped
        try:
            a = json.loads(arguments_text)
            what = str(a.get("command") or a.get("cmd") or a.get("name") or a.get("path") or a.get("file") or a.get("filename") or "")
        except (ValueError, AttributeError):
            what = "?"
        if name == "write_file" and "lines written" in answer:
            self.written.add(os.path.relpath(self.path(what), self.folder))
        self.step({"tool": name, "what": what.strip()[:300], "ok": self.count["failed_runs"] == failed, "thought": round(start - self.last, 1), "took": round(time.time() - start, 1)})
        self.last = time.time()
        return answer


class Patient:
    """The model, but nobody has to wait for its answer after Stop."""

    def __init__(self, model, stop):
        self.model, self.stop = model, stop

    def chat_tools(self, messages, tools, max_tokens):
        out = {}

        def ask():
            try:
                out["answer"] = self.model.chat_tools(messages, tools, max_tokens=max_tokens)
            except Exception as e:
                out["error"] = e
        t = threading.Thread(target=ask, daemon=True)
        t.start()
        while t.is_alive():
            t.join(0.2)
            if self.stop.is_set():
                self.hang_up()
                raise Stopped
        if "error" in out:
            raise out["error"]
        return out["answer"]

    def hang_up(self):
        """Ends the connection, so that the server stops writing and the card is free for the next job. It uses the inner parts of the
        library. If they change one day, the server writes its answer to the end and nobody reads it."""
        try:
            for c in self.model.client._client._transport._pool.connections:
                c._connection._network_stream.get_extra_info("socket").shutdown(socket.SHUT_RDWR)
        except (AttributeError, OSError):
            pass
        self.model.client.close()


class Place:
    """A graphics card, here or in another machine. It holds one model at a time and does one job after the other."""

    def __init__(self, hub):
        self.hub, self.waiting, self.news = hub, collections.deque(), threading.Condition()
        self.key, self.process, self.busy, self.loading, self.hands = None, None, False, False, threading.RLock()
        threading.Thread(target=self.work, daemon=True).start()

    def add(self, job):
        with self.news:
            self.waiting.append(job)
            self.news.notify()

    def work(self):
        while True:
            with self.news:
                self.busy = bool(self.news.wait_for(lambda: self.waiting, IDLE))
                job = self.waiting.popleft() if self.waiting else None
            if job:
                self.hub.do(job, self)
            else:
                self.empty()
            with self.news:
                self.busy = bool(self.waiting)

    def load(self, key, stop):
        """The wanted model answers when this returns."""
        with self.hands:
            self._load(key, stop)

    def _load(self, key, stop):
        m, part = self.hub.models[key], self.hub.part(key)
        now = answering(part["url"], self.hub.key)
        if "start" not in m:                                                   # it is on another machine, nobody here can start it
            if now in ("", "loading"):
                raise Trouble(f"{m['name']} does not answer. " + ("It is still loading, try again in a minute." if now else m.get("help") or "Start it on its machine first."))
            self.key = key
            return
        if self.key == key and now == m["alias"]:
            return
        self.empty()
        now = answering(part["url"], self.hub.key)
        if now == m["alias"]:                                                  # somebody started it in a terminal: we use it, and never stop it
            self.key = key
            return
        if now:
            raise Trouble(f"Another model ({now}) runs on the PC, started in a terminal. Stop it there with Ctrl+C, then send this again.")
        log = os.path.join(self.hub.folder, f"server_{key}.log")
        with open(log, "wb") as f:
            self.process = subprocess.Popen(["bash", "-c", m["start"]], cwd=AGENTS, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        self.key, self.loading, start = key, True, time.time()
        try:
            while (now := answering(part["url"], self.hub.key)) in ("", "loading"):
                if stop.wait(1):
                    raise Stopped
                if self.process.poll() is not None:
                    raise Trouble(f"{m['name']} did not start. The end of its log:\n{end_of(log)}")
                if time.time() - start > LOADING:
                    raise Trouble(f"{m['name']} was not ready after an hour. The end of its log:\n{end_of(log)}")
            if now != m["alias"]:
                raise Trouble(f"{m['name']} was started, but {now} answers. Does the alias in models.json fit?")
        except (Stopped, Trouble):
            self.empty()
            raise
        finally:
            self.loading = False

    def empty(self):
        """Stops the model that we have started. Only then the memory of the card is free again."""
        with self.hands:
            self._empty()

    def _empty(self):
        p, self.process, self.key = self.process, None, None
        if p is None:
            return
        for sign, seconds in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(p.pid, sign)
                p.wait(seconds)
                for _ in range(4 * seconds):
                    os.killpg(p.pid, 0)                                        # an error when nobody of the group is left
                    time.sleep(0.25)
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                pass


class Hub:
    """All jobs, and everything that happens to them."""

    def __init__(self, folder=RUNS, models=os.path.join(HERE, "models.json"), sandbox_mode="bwrap"):
        self.folder, self.lock, self.stops, self.places, self.seen = os.path.realpath(folder), threading.RLock(), {}, {}, {}
        os.makedirs(self.folder, exist_ok=True)
        self.cfg = load_config()
        self.key = self.cfg.pop("_key")
        with open(models, encoding="utf-8") as f:
            both = json.load(f)
        self.models, self.tests = both["models"], both["tests"]
        self.mode = sandbox.resolve_mode(sandbox_mode, hide=(AGENTS, HERE))[0]
        self.jobs = {}
        for d in sorted(os.listdir(self.folder)):
            try:
                with open(os.path.join(self.folder, d, "job.json"), encoding="utf-8") as f:
                    job = json.load(f)
            except (OSError, ValueError):
                continue
            if job["state"] in ACTIVE:                                         # the program ended in the middle of it
                job.update(state="stopped", note="The program on the PC was started again in the meantime.", ended=job.get("ended") or time.time())
            self.jobs[job["id"]] = job

    # small helpers
    def path(self, job, *names):
        return os.path.join(self.folder, job["id"], *names)

    def change(self, job, **news):
        """Every change of a job goes through here: it is saved, and the page sees it at its next look."""
        with self.lock:
            job.update(news)
            write_json(self.path(job, "job.json"), job)

    def part(self, key):
        """The part of config.json that says how to talk to this model."""
        name = self.models[key].get("part", "coder")
        if name not in self.cfg:
            raise Trouble(f'config.json on the PC has no part "{name}".')
        return self.cfg[name]

    def place(self, key):
        """The card of this model: one for all that are started here, one for every other address."""
        name = "here" if "start" in self.models[key] else self.part(key)["url"]
        with self.lock:
            if name not in self.places:
                self.places[name] = Place(self)
            return self.places[name]

    # what the phone can ask for
    def add(self, wish):
        """New jobs, one for each model that was picked. Returns their ids."""
        text, test, parent = str(wish.get("text") or "").strip(), wish.get("test"), wish.get("parent")
        models = [m for m in dict.fromkeys(wish.get("models") or []) if m in self.models]
        if not models:
            raise Trouble("Pick a model first.")
        if test is not None and test not in self.tests:
            raise Trouble("There is no such test.")
        if test is None and not text:
            raise Trouble("Write what the program should do.")
        if len(text) > 20000:
            raise Trouble("This text is too long, at most 20,000 characters.")
        if parent is not None and parent not in self.jobs:
            raise Trouble("The earlier job is not there any more.")
        group = wish.get("group") if wish.get("group") in self.jobs else None      # the same prompt for one more model
        out = []
        for m in models:
            place = self.place(m)
            with self.lock:
                name, n = time.strftime("%Y%m%d-%H%M%S"), 1
                while os.path.exists(os.path.join(self.folder, name)):
                    n += 1
                    name = time.strftime("%Y%m%d-%H%M%S") + f"-{n}"
                os.makedirs(os.path.join(self.folder, name))
                job = {"id": name, "kind": "test" if test else "prompt", "title": self.tests[test]["name"] if test else text.splitlines()[0][:120], "text": text, "test": test,
                       "model": m, "model_name": self.models[m]["name"], "big": bool(wish.get("big")) and not test, "parent": parent, "group": group or (out[0] if out else name),
                       "state": "waiting", "note": "", "created": time.time(), "started": None, "ended": None, "steps": []}
                self.jobs[name], self.stops[name] = job, threading.Event()
                self.change(job)
            out.append(name)
            place.add(job)
        return out

    def stop(self, name):
        job = self.jobs[name]
        if name in self.stops:
            self.stops[name].set()
        with self.lock:
            if job["state"] == "waiting":
                self.change(job, state="stopped", ended=time.time())
        stop_scripts(self.path(job))

    def free_card(self):
        place = self.places.get("here")
        if place and place.busy:
            raise Trouble("The model is working. Stop the job first.")
        if place:
            place.empty()

    # the work
    def do(self, job, place):
        """One job from the beginning to the end. Whatever happens, the next one can follow."""
        stop = self.stops[job["id"]]
        if job["state"] != "waiting":                                          # stopped before it began
            return
        state, note = "done", ""
        try:
            self.change(job, state="loading", started=time.time())
            place.load(job["model"], stop)
            part = self.part(job["model"])
            model = Model(job["model"], part["url"], self.key, part.get("model", job["model"]), sampling=part.get("sampling"), extra_body=part.get("extra_body"), timeout=900)
            info = model.server_info()
            self.change(job, state="working", loaded=time.time(), code=code_version(),
                        server={"file": os.path.basename(str(info.get("model_path") or "")), "build": info.get("build_info"), "context": info.get("n_ctx")})
            state, note = self.run_test(job, part, stop) if job["kind"] == "test" else self.run_prompt(job, model, info, stop)
            if stop.is_set():
                raise Stopped
        except Stopped:
            state, note = "stopped", ""
        except Trouble as e:
            state, note = "failed", str(e)
        except RuntimeError as e:                                              # builder.py: the server is gone
            state, note = "failed", f"The model does not answer any more. {str(e)[:300]}\n{end_of(os.path.join(self.folder, 'server_' + job['model'] + '.log'), 600)}".strip()
        except Exception as e:
            traceback.print_exc()
            state, note = "failed", f"A mistake in the program on the PC: {type(e).__name__}: {str(e)[:300]}"
        picture = next((f["path"] for f in self.files(job) if f["kind"] == "picture"), None) if state == "done" else None
        self.change(job, state=state, note=note, ended=time.time(), picture=picture)
        print(f"{time.strftime('%H:%M')}  {job['model_name']}: {job['title'][:60]}: {state}, {(job['ended'] - job['started']) / 60:.1f} min", flush=True)

    def story(self, job):
        """What was asked before, from the first prompt on."""
        out = []
        while job.get("parent") in self.jobs:
            job = self.jobs[job["parent"]]
            out.insert(0, job)
        return out

    def limits(self, job):
        """Limits for the last run. A big job gets what is free, at most what models.json allows next to its model."""
        if not job["big"]:
            return dict(SMALL)
        free = ram_free()
        gb = min([self.models[job["model"]].get("ram_gb", BIG["ram_gb"])] + ([int(free - 2)] if free else []))
        if gb < 2:
            raise Trouble(f"Only {free:.0f} GB of memory are free on the PC. That is not enough for a big job.")
        return {**BIG, "ram_gb": gb, "threads": min(BIG["threads"], machine.cores())}

    def run_prompt(self, job, model, info, stop):
        work, eyes, last = self.path(job, "work"), bool((info.get("modalities") or {}).get("vision")), self.limits(job)
        os.makedirs(work, exist_ok=True)
        task, before = job["text"], self.story(job)
        inherited = set()
        if before:
            parent = before[-1]
            inherited = set(program_files(self.path(parent, "work"), parent.get("written") or ()))
            copy_files(inherited, self.path(parent, "work"), work)
            task = ("Your folder has the program of an earlier task. What was asked before:\n\n" + "\n\n".join(j["text"] for j in before) + "\n\nWhat has to change now:\n\n" + job["text"])
            if parent["state"] == "failed":
                task += f"\n\nThe last run of the earlier program failed: {parent['note']}\n{(parent.get('check') or {}).get('err', '')}"
        with open(PROMPT, encoding="utf-8") as f:
            system = f.read()
        for mark, wanted in (("[eyes] ", eyes), ("[big] ", job["big"]), ("[small] ", not job["big"])):      # lines that are only for some jobs
            system = re.sub("(?m)^" + re.escape(mark) + ("" if wanted else r".*\n"), "", system)
        for name, value in (("threads", SMALL["threads"]), ("last_ram", last["ram_gb"]), ("last_threads", last["threads"]), ("last_minutes", last["timeout"] // 60)):
            system = system.replace("{" + name + "}", str(value))
        context = info.get("n_ctx") or CONTEXT

        def step(s):
            self.change(job, steps=job["steps"] + [s])
        shop = Shop(work, self.mode, stop, step, eyes=eyes, **SMALL)
        shop.written |= inherited
        result = build(Patient(model, stop), system, task, shop, self.path(job, "transcript.md"), max_steps=STEPS, max_context=min(self.models[job["model"]].get("context", CONTEXT), int(0.85 * context)),
                       max_tokens=min(TOKENS, context // 2))
        self.change(job, state="checking", result=result, written=sorted(shop.written))
        return self.again(job, last, stop)

    def again(self, job, limits, stop):
        """Runs the finished program from zero, in an empty folder. (state, what the person has to know)"""
        folder = self.path(job, "again")
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        names = program_files(self.path(job, "work"), job["written"])
        if "run.sh" not in names:
            return "failed", f"{job['model_name']} did not write run.sh, so nobody knows how to start its program."
        copy_files(names, self.path(job, "work"), folder)
        shop = Workshop(folder, self.mode, **limits)
        if stop.is_set():
            raise Stopped
        rc, out, err, info = shop.command("bash run.sh")
        self.change(job, check={"ok": rc == 0, "exit": rc, "seconds": info["seconds"], "peak_mb": info["peak_mb"], "out": cut(out.strip(), 6000), "err": cut(err.strip(), 3000), **limits})
        if rc == 0:
            return "done", ""
        why = "it took too long or used too much memory" if rc is None else f"exit code {rc}"
        return "failed", f"The program does not run from zero ({why}). Tap Change it and say what to repair, the model sees the error."

    def run_test(self, job, part, stop):
        """An eval of this repository, with the picked model in the place of the coder."""
        config, log = self.path(job, "config.json"), self.path(job, "log.txt")
        with os.fdopen(os.open(config, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            json.dump({**self.cfg, "coder": part}, f)
        env = dict(os.environ, AGENTS_CONFIG=config, LLM_API_KEY=self.key, PYTHONUNBUFFERED="1", PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
        with open(log, "wb") as f:
            line = self.tests[job["test"]]["run"].replace("{context}", str(self.models[job["model"]].get("context", CONTEXT)))
            p = subprocess.Popen(["bash", "-c", line], cwd=AGENTS, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        while p.poll() is None:
            if stop.wait(0.5):
                for sign, seconds in ((signal.SIGINT, 15), (signal.SIGKILL, 5)):       # Ctrl+C first: the evals save what is finished
                    try:
                        os.killpg(p.pid, sign)
                        p.wait(seconds)
                        break
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        pass
                raise Stopped
        return ("done", "") if p.returncode == 0 else ("failed", "The test ended with an error. The end of its output says why.")

    # what the page sees
    def files(self, job):
        """Pictures first, then the program, then the rest. From the last run if there was one."""
        out = []
        for part in ("again", "work"):
            base = self.path(job, part)
            for d, dirs, names in os.walk(base):
                dirs[:] = [x for x in dirs if not x.startswith((".", "__")) and x != "tmp"]
                for n in names:
                    p, end = os.path.join(d, n), os.path.splitext(n)[1].lower()
                    if n.startswith(".") or os.path.islink(p) or not os.path.isfile(p):
                        continue
                    size = os.path.getsize(p)
                    with open(p, "rb") as f:
                        if f.read(4) == b"\x7fELF":                             # a compiled program, nothing to look at
                            continue
                    kind = ("picture" if end in PICTURES and size < 6_000_000 else "page" if end == ".html" and size < 20_000_000 else "code" if end in CODE and size < 500_000 else
                            "text" if end in TEXT and size < 500_000 else "data")
                    out.append({"path": f"{part}/{os.path.relpath(p, base)}", "name": os.path.relpath(p, base), "kb": round(size / 1000, 1), "kind": kind})
            if out:
                break
        order = ["picture", "page", "code", "text", "data"]
        return sorted(out, key=lambda f: (order.index(f["kind"]), f["name"]))[:60]

    def short(self, job):
        """One job in the list."""
        steps = "".join(LETTER.get(s["tool"], "o") if s["ok"] else "x" for s in job["steps"])
        out = {k: job.get(k) for k in ("id", "kind", "title", "model", "model_name", "big", "group", "state", "created", "started", "loaded", "ended")} | {"strip": steps}
        if job["state"] == "loading" and "start" in self.models.get(job["model"], {}):
            out["download"] = download(os.path.join(self.folder, f"server_{job['model']}.log"))
        if job["kind"] == "test":
            found = re.findall(r"\[(\d+)/(\d+)\]", end_of(self.path(job, "log.txt"), 6000))
            out["progress"] = [int(x) for x in found[-1]] if found else None
        else:
            out["picture"] = job.get("picture")
            out["ran_again"] = (job.get("check") or {}).get("ok")
        return out

    def state(self):
        now = time.time()
        if now - self.seen.get("time", 0) > 4:                                 # nvidia-smi takes a moment, so not for every look
            self.seen = {"time": now, "card": card(), "heat": machine.temperature(), "limit": machine.limit_ghz(), "ram": ram_free()}
        here = self.places.get("here")
        with self.lock:
            jobs = [self.short(j) for j in sorted(self.jobs.values(), key=lambda j: j["created"], reverse=True)[:40]]
        return {"now": now, "models": [{"key": k, "name": m["name"], "about": m.get("about", ""), "here": "start" in m} for k, m in self.models.items()],
                "tests": [{"key": k, "name": t["name"], "about": t["about"]} for k, t in self.tests.items()],
                "loaded": here.key if here and not here.loading else None, "loading": here.key if here and here.loading else None,
                "machine": {k: v for k, v in self.seen.items() if k != "time"}, "big": {**BIG, "threads": min(BIG["threads"], machine.cores())}, "jobs": jobs}

    def one(self, name):
        with self.lock:
            job = json.loads(json.dumps(self.jobs[name]))
        same = [self.short(j) for j in list(self.jobs.values()) if j["group"] == job["group"] and j["id"] != name]
        return {**job, **self.short(job), "now": time.time(), "files": self.files(job), "same": same, "log": end_of(self.path(job, "log.txt"), 12000) if job["kind"] == "test" else "",
                "transcript": os.path.exists(self.path(job, "transcript.md"))}

    def close(self):
        for name, job in list(self.jobs.items()):
            if job["state"] in ACTIVE:
                self.stop(name)
        sandbox.stop_all()
        if "here" in self.places:
            self.places["here"].empty()


class Page(BaseHTTPRequestHandler):
    """The web server. hub and who (what tailnet() returns) are set in serve()."""
    protocol_version = "HTTP/1.1"
    hub, who = None, (None, None)

    def log_message(self, *a):
        pass

    def allowed(self):
        """The PC itself, or its owner over Tailscale. Tailscale writes the login into the request and throws away what others put there. Without a login
        (a shared or public address) there is no answer, and neither for a strange host name (a web page that points its own name to this PC)."""
        host, login = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower(), self.headers.get("Tailscale-User-Login")
        if login is None:
            return host in ("localhost", "127.0.0.1") and "X-Forwarded-For" not in self.headers
        if Page.who[1] is None:
            Page.who = tailnet()
        return Page.who[1] is not None and (host, login) == Page.who

    def send(self, data, kind="application/json", code=200, **headers):
        data = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode() if kind == "application/json" else data.encode()
        self.send_response(code)
        for k, v in {"Content-Type": kind, "Content-Length": str(len(data)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Frame-Options": "SAMEORIGIN",
                     "Cross-Origin-Resource-Policy": "same-origin", "Referrer-Policy": "no-referrer", **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_GET(self):
        path = unquote(self.path.split("?")[0])
        if not self.allowed():
            return self.send({"error": "Only the owner of this PC gets an answer."}, code=403)
        try:
            if path == "/":
                with open(os.path.join(HERE, "page.html"), "rb") as f:
                    return self.send(f.read(), "text/html; charset=utf-8", Content_Security_Policy="default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:")
            if path == "/icon.png":
                with open(os.path.join(HERE, "icon.png"), "rb") as f:
                    return self.send(f.read(), "image/png", Cache_Control="max-age=86400")
            if path == "/manifest.json":
                return self.send({"name": "PC lab", "short_name": "PC lab", "start_url": "/", "display": "standalone", "background_color": "#f2fcfd", "theme_color": "#f2fcfd",
                                  "icons": [{"src": "/icon.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}]})
            if path == "/api/state":
                return self.send(self.hub.state())
            if path.startswith("/api/jobs/"):
                return self.send(self.hub.one(path.split("/")[3]))
            if path.startswith("/files/"):
                return self.file(*path.split("/", 3)[2:])
        except (KeyError, IndexError, TypeError):
            pass
        except (BrokenPipeError, ConnectionResetError):
            return None
        return self.send({"error": "There is nothing here."}, code=404)

    do_HEAD = do_GET

    def file(self, name, path):
        """A file of a job. A model has written it, so a page or a drawing may not do anything here: it gets no name, no network and no access to this program."""
        base = os.path.realpath(self.hub.path(self.hub.jobs[name]))
        p, end = os.path.realpath(os.path.join(base, path)), os.path.splitext(path)[1].lower()
        if not (p.startswith((os.path.join(base, "again") + os.sep, os.path.join(base, "work") + os.sep)) or p == os.path.join(base, "transcript.md")) or not os.path.isfile(p):
            return self.send({"error": "There is no such file."}, code=404)
        kind, rules = "application/octet-stream", "sandbox; default-src 'none'"
        if end in PICTURES:
            kind, rules = PICTURES[end], "sandbox; default-src 'none'; style-src 'unsafe-inline'"
        elif end == ".html":
            kind, rules = "text/html; charset=utf-8", "sandbox allow-scripts; default-src 'unsafe-inline' 'unsafe-eval' data: blob:"
        elif end in CODE + TEXT:
            kind = "text/plain; charset=utf-8"
        with open(p, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            self.send_response(200)
            for k, v in (("Content-Type", kind), ("Content-Length", str(size)), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"), ("Content-Security-Policy", rules),
                         ("Cross-Origin-Resource-Policy", "same-origin"), *([("Content-Disposition", "attachment")] if kind == "application/octet-stream" else [])):
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                shutil.copyfileobj(f, self.wfile)
        return None

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(size, 200_000))
        self.close_connection = size > 200_000
        if not self.allowed() or self.headers.get("X-Phone") != "1":            # a strange web page cannot send this header
            return self.send({"error": "Only the owner of this PC gets an answer."}, code=403)
        try:
            wish = json.loads(body or b"{}")
            if self.path == "/api/jobs":
                return self.send({"ids": self.hub.add(wish)})
            if self.path == "/api/free":
                self.hub.free_card()
                return self.send({})
            if self.path.startswith("/api/jobs/") and self.path.endswith("/stop"):
                self.hub.stop(self.path.split("/")[3])
                return self.send({})
        except Trouble as e:
            return self.send({"error": str(e)}, code=400)
        except (KeyError, ValueError, AttributeError, TypeError):
            return self.send({"error": "This request makes no sense."}, code=400)
        return self.send({"error": "There is nothing here."}, code=404)


def serve(hub, port=PORT, who=(None, None)):
    """The web server, only for this PC. It runs in the background."""
    Page.hub, Page.who = hub, who
    server = ThreadingHTTPServer(("127.0.0.1", port), Page)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--models", default=os.path.join(HERE, "models.json"), help="another list of models and tests")
    ap.add_argument("--runs", default=RUNS, help="another folder for the jobs")
    a = ap.parse_args()
    hub, who = Hub(a.runs, a.models), tailnet()                                # without the sandbox it stops here
    try:
        serve(hub, a.port, who)
    except OSError as e:
        raise SystemExit(f"Port {a.port} is taken. Does this program run already in another window? ({e})")
    print(f"On this PC:    http://localhost:{a.port}")
    if who[0]:
        print(f"On the phone:  https://{who[0]}\n\nOnly the first time, in another window:  sudo tailscale serve --bg {a.port}\n"
              "If it prints a link, open it and allow HTTPS for your network. After that it works by itself, also after a restart.")
    else:
        print("On the phone:  not yet, Tailscale does not answer on this PC.")
    print("\nLeave this window open. Ctrl+C ends everything, also the model.\n", flush=True)
    awake = None
    if shutil.which("systemd-inhibit"):
        awake = subprocess.Popen(["systemd-inhibit", "--what=idle:sleep", "--who=agents", "--why=the phone may send work", "sleep", "infinity"], stderr=subprocess.DEVNULL)
    for sign in (signal.SIGTERM, signal.SIGHUP):                                # SIGHUP: somebody closed the window. The model must not stay on the card
        signal.signal(sign, signal.default_int_handler)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        for sign in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sign, signal.SIG_IGN)
    try:
        print("\nStopping ...", flush=True)
    except OSError:
        pass
    hub.close()
    if awake:
        awake.terminate()
    os._exit(0)


if __name__ == "__main__":
    main()
