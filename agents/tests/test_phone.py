"""phone/server.py: a prompt becomes a program that runs again from zero, models change, Stop works, and nobody else gets an answer. With stand-ins for the models."""
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

import pytest

from conftest import AGENTS

pytestmark = pytest.mark.skipif(sys.platform != "linux" or not shutil.which("bash"), reason="runs on the PC (Linux)")
sys.path.insert(0, os.path.join(AGENTS, "phone"))
import sandbox  # noqa: E402
import server  # noqa: E402

STANDIN = os.path.join(AGENTS, "tests", "standin_model.py")
DRAW = "import struct, zlib\nn = open('n.txt').read().strip()\nrow = b'\\0' + bytes([0, 7, 100]) * 8\n" \
       "part = lambda k, d: struct.pack('>I', len(d)) + k + d + struct.pack('>I', zlib.crc32(k + d))\n" \
       "open('map.png', 'wb').write(b'\\x89PNG\\r\\n\\x1a\\n' + part(b'IHDR', struct.pack('>IIBBBBB', 8, 8, 8, 2, 0, 0, 0)) + part(b'IDAT', zlib.compress(row * 8)) + part(b'IEND', b''))\n" \
       "print('drew', n)\n"


def write(name, text, **more):
    return {"tool": "write_file", "args": {"name": name, "text": text}, **more}


def run(command, **more):
    return {"tool": "run", "args": {"command": command}, **more}


def finish(text, **more):
    return {"tool": "finish", "args": {"summary": text}, **more}


GOOD = [write("draw.py", DRAW), run("python3 draw.py"), write("run.sh", "set -e\necho 42 > n.txt\npython3 draw.py\n"), run("bash run.sh"), {"tool": "view_image", "args": {"name": "map.png"}}, finish("The answer is 42.")]
PLAYS = [
    {"if": "warmer", "turns": [run("cat draw.py run.sh"), {"tool": "edit_file", "args": {"name": "draw.py", "old": "drew", "new": "drew it warmer"}}, finish("Warmer now.")]},
    {"if": "a good one", "turns": GOOD},
    {"if": "no start", "turns": [write("a.py", "print(1)"), finish("done")]},
    {"if": "leftover", "turns": [run("echo 7 > n.txt"), write("run.sh", "cat n.txt\n"), run("bash run.sh"), finish("It works here.")]},      # n.txt is not made by run.sh
    {"if": "a long script", "turns": [write("run.sh", "echo hi"), run("sleep 60; echo end"), finish("done")]},
    {"if": "a long thought", "turns": [write("run.sh", "echo hi"), finish("done", wait=60)]},
    {"if": "a big one", "turns": [write("run.sh", "echo threads $OMP_NUM_THREADS size ${1:-full}"), run("bash run.sh small"), finish("Small works.")]},
    {"if": "a page", "turns": [write("run.sh", "echo '<script>1</script>' > a.html; echo '<svg/>' > b.svg; ln -s /etc/passwd c.txt; mkdir -p tmp .hidden; echo x > tmp/t.txt; echo x > .hidden/h.txt; head -c 2000 /dev/zero > d.bin"),
                               finish("a page")]},
]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """The program in its own folder, with models that only pretend. lab.ask(path, body) is what the page does."""
    def free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]
    port, far, plays, hidden = free_port(), free_port(), tmp_path / "plays.json", set(sandbox.HIDE)
    plays.write_text(json.dumps(PLAYS))
    (tmp_path / "config.json").write_text(json.dumps({"coder": {"url": f"http://127.0.0.1:{port}/v1", "model": "x"}, "researcher": {"url": f"http://127.0.0.1:{far}/v1", "model": "y"}, "api_key": "the-key"}))
    monkeypatch.setenv("AGENTS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    def line(alias, port=port, more=""):
        return f"exec {sys.executable} {STANDIN} --alias {alias} --port {port} --plays {plays} {more}"
    (tmp_path / "models.json").write_text(json.dumps({
        "models": {"muse": {"name": "Muse", "alias": "muse", "start": line("muse")}, "qwen": {"name": "Qwen", "alias": "qwen", "start": line("qwen", more="--blind")},
                   "broken": {"name": "Broken", "alias": "broken", "start": line("broken", more="--dies")}, "slow": {"name": "Slow", "alias": "slow", "start": line("slow", more="--loading 60")},
                   "laptop": {"name": "Laptop", "part": "researcher", "help": "Start it there first."}},
        "tests": {"count": {"name": "Count", "about": "counts", "run": f"{sys.executable} {tmp_path / 'count.py'} {{context}}"}}}))
    (tmp_path / "count.py").write_text("import json, os, sys, time\nc = json.load(open(os.environ['AGENTS_CONFIG']))\nprint('[1/3] asks', sys.argv[1], c['coder']['url'], os.environ['LLM_API_KEY'] == 'the-key', os.getcwd())\n"
                                       "try:\n    time.sleep(float(open(sys.path[0] + '/wait').read()) if os.path.exists(sys.path[0] + '/wait') else 0)\nexcept KeyboardInterrupt:\n    sys.exit(print('saved before the end'))\n"
                                       "print('[3/3] ready\\n| a | b |\\n|---|---|\\n| 1 | 2 |')\n")

    class Lab:
        home, model_port, laptop_port, start_line = tmp_path, port, far, staticmethod(line)

        def __init__(self):
            self.hub = server.Hub(str(tmp_path / "runs"), str(tmp_path / "models.json"), "auto")
            self.web = server.serve(self.hub, 0, ("pc.tail1.ts.net", "me@example.com"))

        def raw(self, path, body=None, method=None, **headers):
            c = http.client.HTTPConnection("127.0.0.1", self.web.server_address[1], timeout=20)
            c.request(method or ("GET" if body is None else "POST"), path, None if body is None else json.dumps(body), {"X-Phone": "1", **{k.replace("_", "-"): v for k, v in headers.items()}})
            r = c.getresponse()
            return r.status, r.headers, r.read()

        def ask(self, path, body=None, **headers):
            status, _, data = self.raw(path, body, **headers)
            return {"status": status, **json.loads(data)}

        def start(self, text=None, model="muse", **more):
            return self.ask("/api/jobs", {"text": text, "models": [model], **more})["ids"][0]

        def wait(self, name, until=("done", "failed", "stopped"), seconds=40):
            end = time.time() + seconds
            while (j := self.ask(f"/api/jobs/{name}"))["state"] not in until:
                assert time.time() < end, j
                time.sleep(0.05)
            return j

        def requests(self):
            path = f"{plays}.log"
            return [json.loads(x) for x in open(path, encoding="utf-8") if x.startswith("{")] if os.path.exists(path) else []

        def close(self):
            self.hub.close()
            self.web.shutdown()
    one = Lab()
    yield one
    one.close()
    sandbox.HIDE.clear()
    sandbox.HIDE.update(hidden)


def closed(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


# who gets an answer ----------------------------------------------------------------------------
def test_only_the_owner_gets_an_answer(lab):
    me = {"Host": "pc.tail1.ts.net", "Tailscale_User_Login": "me@example.com", "X_Forwarded_For": "100.99.1.2"}
    assert lab.raw("/api/state")[0] == 200 and lab.raw("/api/state", **me)[0] == 200 and lab.raw("/", **me)[0] == 200
    for wrong in ({"Host": "evil.example"}, {**me, "Tailscale_User_Login": "guest@example.com"}, {**me, "Host": "evil.example"}, {"Host": "pc.tail1.ts.net"},       # another host name, a guest, no login
                  {"X_Forwarded_For": "8.8.8.8"}, {"Host": "localhost", "X_Forwarded_For": "8.8.8.8"}):                                                           # opened to the internet by mistake
        for path in ("/", "/api/state", "/files/x/work/a"):
            assert lab.raw(path, **wrong)[0] == 403, wrong
        assert lab.raw("/api/jobs", {"text": "a good one", "models": ["muse"]}, **wrong)[0] == 403
    assert lab.raw("/api/jobs", {"text": "a good one", "models": ["muse"]}, X_Phone="0")[0] == 403                                                                # what a strange page can send
    assert lab.raw("/api/jobs", method="OPTIONS")[0] == 501 and not lab.hub.jobs
    assert lab.web.server_address[0] == "127.0.0.1"


def test_without_tailscale_only_this_pc(lab, monkeypatch):
    monkeypatch.setattr(server.Page, "who", (None, None))
    monkeypatch.setattr(server, "tailnet", lambda: (None, None))
    assert lab.raw("/api/state")[0] == 200 and lab.raw("/api/state", Host="pc.tail1.ts.net", Tailscale_User_Login="me@example.com")[0] == 403


def test_the_owner_is_read_from_tailscale(tmp_path, monkeypatch):
    tool = tmp_path / "tailscale"
    tool.write_text('#!/bin/sh\necho \'{"Self": {"UserID": 7, "DNSName": "PC.tail1.ts.net."}, "User": {"7": {"LoginName": "me@example.com"}, "8": {"LoginName": "guest@example.com"}}}\'\n')
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    assert server.tailnet() == ("pc.tail1.ts.net", "me@example.com")
    tool.write_text("#!/bin/sh\necho 'not running'\n")
    assert server.tailnet() == (None, None)


# from the prompt to the picture ------------------------------------------------------------------
def test_a_prompt_becomes_a_program_that_runs_from_zero(lab):
    j = lab.wait(lab.start("a good one\nwith a second line"))
    assert (j["state"], j["note"], j["title"], j["strip"], j["result"]["summary"]) == ("done", "", "a good one", "wxwrl", "The answer is 42.")          # its first run failed: no n.txt yet
    assert j["check"]["ok"] and j["check"]["out"] == "drew 42" and j["ran_again"] and j["server"] == {"file": "muse.gguf", "build": "stand-in", "context": 32768}
    assert [(f["name"], f["kind"], f["path"]) for f in j["files"]] == [("map.png", "picture", "again/map.png"), ("draw.py", "code", "again/draw.py"), ("run.sh", "code", "again/run.sh"), ("n.txt", "text", "again/n.txt")]
    status, head, data = lab.raw(f"/files/{j['id']}/again/map.png")
    assert status == 200 and head["Content-Type"] == "image/png" and data.startswith(b"\x89PNG") and head["Content-Security-Policy"].startswith("sandbox;")
    assert lab.raw(f"/files/{j['id']}/again/draw.py")[1]["Content-Type"].startswith("text/plain") and b"The answer is 42" in lab.raw(f"/files/{j['id']}/transcript.md")[2]
    s = lab.ask("/api/state")
    assert s["loaded"] == "muse" and s["jobs"][0]["picture"] == "again/map.png" and s["jobs"][0]["strip"] == "wxwrl" and "steps" not in s["jobs"][0]
    first = lab.requests()[0]
    assert "at most 40 tool calls" in first["system"] and "view_image" in first["system"] and "300 seconds, 4 GB of memory and 8 threads" in first["system"] and "big job" not in first["system"]
    assert not re.search(r"\{\w+\}|^\[", first["system"], re.M) and first["task"] == "a good one\nwith a second line" and first["max_tokens"] == 16384           # half of the small context


def test_what_does_not_run_from_zero_is_not_done(lab):
    j = lab.wait(lab.start("no start"))
    assert j["state"] == "failed" and "did not write run.sh" in j["note"]
    j = lab.wait(lab.start("leftover"))
    assert j["steps"][-1]["ok"] and j["state"] == "failed" and "exit code 1" in j["note"] and "n.txt" in j["check"]["err"] and not j["ran_again"]


def test_change_it_goes_on_with_the_program(lab):
    a = lab.start("a good one")
    lab.wait(a)
    b = lab.wait(lab.start("make it warmer", parent=a))
    assert b["state"] == "done" and b["check"]["out"] == "drew it warmer 42" and "set -e" in lab.requests()[-2]["last"]      # it sees the old files
    task = lab.requests()[-1]["task"]
    assert "a good one" in task and task.endswith("What has to change now:\n\nmake it warmer") and lab.ask(f"/api/jobs/{a}")["check"]["out"] == "drew 42"      # the first one stays as it was
    c = lab.wait(lab.start("even warmer", parent=b["id"]))
    assert c["check"]["out"] == "drew it warmer it warmer 42" and lab.requests()[-1]["task"].count("make it warmer") == 1
    broken = lab.wait(lab.start("leftover"))
    lab.wait(lab.start("warmer", parent=broken["id"]))
    assert "The last run of the earlier program failed" in lab.requests()[-1]["task"] and "n.txt" in lab.requests()[-1]["task"]


def test_a_big_job_gets_its_limits_only_at_the_end(lab, monkeypatch):
    monkeypatch.setattr(server, "ram_free", lambda: 13.7)
    monkeypatch.setattr(server.machine, "cores", lambda: 6)
    j = lab.wait(lab.start("a big one", big=True))
    system = lab.requests()[0]["system"]
    assert j["state"] == "done" and j["check"]["out"] == "threads 6 size full" and (j["check"]["ram_gb"], j["check"]["timeout"]) == (11, 3600)
    assert "11 GB of memory, 6 threads and 60 minutes" in system and 'run "bash run.sh small" once more' in system and "300 seconds, 4 GB" in system and "The same limits hold" not in system
    monkeypatch.setattr(server, "ram_free", lambda: 3.2)
    assert "Only 3 GB" in lab.wait(lab.start("a big one", big=True))["note"]


def test_files_of_a_model_cannot_do_anything(lab):
    j = lab.wait(lab.start("a page"))
    assert [(f["name"], f["kind"]) for f in j["files"]] == [("b.svg", "picture"), ("a.html", "page"), ("run.sh", "code"), ("d.bin", "data")]                    # no link, no hidden folder, no tmp
    base = f"/files/{j['id']}"
    rules = lab.raw(f"{base}/again/a.html")[1]["Content-Security-Policy"]
    assert rules.startswith("sandbox allow-scripts;") and "same-origin" not in rules and "http" not in rules and lab.raw(f"{base}/again/b.svg")[1]["Content-Security-Policy"].startswith("sandbox;")
    assert lab.raw(f"{base}/again/d.bin")[1]["Content-Disposition"] == "attachment"
    (lab.home / "secret.txt").write_text("secret")
    for path in ("again/c.txt", "job.json", "again/../job.json", "../../secret.txt", "%2e%2e/%2e%2e/secret.txt", "again/%2e%2e/job.json", "/etc/passwd", "again", ""):
        assert lab.raw(f"{base}/{path}")[0] == 404, path
    assert lab.raw("/files/nobody/work/a")[0] == 404 and lab.raw("/files")[0] == 404 and lab.raw("/api/jobs/nobody")[0] == 404 and lab.raw("/x")[0] == 404


# Stop ----------------------------------------------------------------------------------------------
def test_stop_ends_a_script_a_thought_and_the_loading(lab):
    a, b, c = lab.start("a long script"), lab.start("a long thought"), lab.start("a good one")
    lab.wait(a, ("working",))
    while not lab.hub.jobs[a]["steps"] or not sandbox.RUNNING:
        time.sleep(0.05)
    start = time.time()
    assert lab.ask(f"/api/jobs/{a}/stop", {})["status"] == 200 and lab.wait(a)["state"] == "stopped"
    lab.wait(b, ("working",))
    while len(lab.requests()) < 4:                                              # two of the script, two of the thought
        time.sleep(0.05)
    lab.ask(f"/api/jobs/{b}/stop", {})
    assert lab.wait(b)["state"] == "stopped" and lab.wait(c)["state"] == "done" and time.time() - start < 15                                                     # and the next one follows
    assert "hung up" in open(lab.home / "plays.json.log").read()                 # the model does not go on writing for nobody
    d, e = lab.start("a good one", "slow"), lab.start("a good one")
    lab.wait(d, ("loading",))
    assert lab.ask("/api/state")["loading"] in ("slow", None)
    lab.ask(f"/api/jobs/{e}/stop", {})                                            # it still waits
    assert lab.ask(f"/api/jobs/{e}")["state"] == "stopped"
    lab.ask(f"/api/jobs/{d}/stop", {})
    assert lab.wait(d)["state"] == "stopped" and lab.wait(lab.start("a good one"))["state"] == "done"
    assert lab.ask(f"/api/jobs/{e}")["steps"] == [] and lab.ask("/api/jobs/nobody/stop", {})["status"] == 400


# the models ----------------------------------------------------------------------------------------
def test_one_model_at_a_time_on_the_card(lab):
    ids = lab.ask("/api/jobs", {"text": "a good one", "models": ["muse", "qwen", "muse", "nobody"]})["ids"]
    a, b = (lab.wait(i) for i in ids)
    assert len(ids) == 2 and (a["model"], b["model"], a["state"], b["state"]) == ("muse", "qwen", "done", "done") and a["group"] == b["group"] and [s["id"] for s in a["same"]] == [ids[1]]
    assert lab.ask("/api/state")["loaded"] == "qwen"
    blind = [r for r in lab.requests() if r["alias"] == "qwen"][0]
    assert "view_image" not in blind["system"] and "view_image" not in blind["tools"]                                                                            # it has no eyes, so nobody tells it to look
    assert lab.ask("/api/free", {})["status"] == 200 and closed(lab.model_port) and lab.ask("/api/state")["loaded"] is None


def test_a_model_that_cannot_start_says_why(lab):
    j = lab.wait(lab.start("a good one", "broken"))
    assert j["state"] == "failed" and "Broken did not start" in j["note"] and "out of memory on the card" in j["note"]
    assert lab.wait(lab.start("a good one"))["state"] == "done"
    j = lab.wait(lab.start("a good one", "laptop"))
    assert j["state"] == "failed" and j["note"] == "Laptop does not answer. Start it there first."


def test_a_model_from_a_terminal_is_used_and_not_stopped(lab):
    p = subprocess.Popen(["bash", "-c", lab.start_line("muse")], stdout=subprocess.DEVNULL)
    try:
        while server.answering(f"http://127.0.0.1:{lab.model_port}/v1", "k") != "muse":
            time.sleep(0.05)
        assert lab.wait(lab.start("a good one"))["state"] == "done"
        j = lab.wait(lab.start("a good one", "qwen"))
        assert j["state"] == "failed" and "Another model (muse) runs on the PC, started in a terminal" in j["note"] and p.poll() is None
    finally:
        p.kill()


def test_the_laptop_thinks_while_the_pc_is_busy(lab):
    p = subprocess.Popen(["bash", "-c", lab.start_line("small", lab.laptop_port)], stdout=subprocess.DEVNULL)
    try:
        while server.answering(f"http://127.0.0.1:{lab.laptop_port}/v1", "k") != "small":
            time.sleep(0.05)
        a = lab.start("a long script")
        lab.wait(a, ("working",))
        assert lab.wait(lab.start("a good one", "laptop"))["state"] == "done" and lab.ask(f"/api/jobs/{a}")["state"] == "working"
        assert lab.ask("/api/free", {})["error"].startswith("The model is working")
    finally:
        p.kill()


# the tests, and what stays ---------------------------------------------------------------------------
def test_an_eval_runs_with_the_picked_model(lab):
    j = lab.wait(lab.start(test="count"))
    assert (j["state"], j["title"], j["progress"], j["kind"]) == ("done", "Count", [3, 3], "test") and "| 1 | 2 |" in j["log"]
    assert f"[1/3] asks 60000 http://127.0.0.1:{lab.model_port}/v1 True {AGENTS}" in j["log"]
    path = lab.hub.path(j, "config.json")
    assert os.stat(path).st_mode & 0o77 == 0 and lab.raw(f"/files/{j['id']}/config.json")[0] == 404
    (lab.home / "wait").write_text("60")
    k = lab.start(test="count")
    while not lab.ask(f"/api/jobs/{k}")["progress"]:
        time.sleep(0.05)
    lab.ask(f"/api/jobs/{k}/stop", {})
    j = lab.wait(k)
    assert j["state"] == "stopped" and "saved before the end" in j["log"]


def test_jobs_are_still_there_after_a_restart(lab):
    a = lab.wait(lab.start("a good one"))["id"]
    path = lab.hub.path(lab.hub.jobs[a], "job.json")
    job = json.load(open(path))
    os.makedirs(lab.home / "runs" / "20260101-000000")
    json.dump({**job, "id": "20260101-000000", "state": "working", "ended": None}, open(lab.home / "runs" / "20260101-000000" / "job.json", "w"))
    again = server.Hub(str(lab.home / "runs"), str(lab.home / "models.json"), "auto")
    assert again.jobs[a]["state"] == "done" and again.jobs["20260101-000000"]["state"] == "stopped" and "started again" in again.jobs["20260101-000000"]["note"]


@pytest.mark.parametrize("sign", [signal.SIGINT, signal.SIGHUP], ids=["ctrl_c", "window_closed"])
def test_the_model_does_not_stay_on_the_card(lab, tmp_path, sign):
    if not sandbox.bwrap_available():
        pytest.skip("the program does not start without the sandbox")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen(["bash", os.path.join(AGENTS, "phone.sh"), "--port", str(port), "--models", str(tmp_path / "models.json"), "--runs", str(tmp_path / "real")],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"], HOME=str(tmp_path)))
    while "Leave this window open" not in (line := p.stdout.readline()):
        assert p.poll() is None, line

    def ask(path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {"X-Phone": "1"})
        return json.loads(c.getresponse().read())
    done, long = (ask("/api/jobs", {"text": t, "models": ["muse"]})["ids"][0] for t in ("a good one", "a long script"))
    while not ask(f"/api/jobs/{long}")["steps"]:
        time.sleep(0.1)
    assert ask(f"/api/jobs/{done}")["state"] == "done" and not closed(lab.model_port)
    p.send_signal(sign)
    assert p.wait(30) == 0 and closed(lab.model_port)


def test_how_far_is_the_download(tmp_path):
    log = tmp_path / "log"
    for text, percent in (("Downloading x.gguf (goes on ...\n  % Total    % Received\n\r  0     0    0     0\r 42 5512M   42 2315M    0     0  60.1M      0  0:01:31  0:00:38  0:00:53 61.0M", 42),
                          ("Downloading x.gguf (goes on ...\n", 0), ("Downloading x.gguf\n100 5512M\nengine: version 1\nloading", None), ("engine: version 1\n", None)):
        log.write_text(text)
        assert server.download(str(log)) == percent, text
    assert server.download(str(tmp_path / "none")) is None


def test_wishes_that_make_no_sense(lab):
    for wish, why in (({"text": "x"}, "Pick a model"), ({"text": " ", "models": ["muse"]}, "Write what"), ({"text": "x", "models": ["nobody"]}, "Pick a model"), ({"text": "x" * 20001, "models": ["muse"]}, "too long"),
                      ({"test": "none", "models": ["muse"]}, "no such test"), ({"text": "x", "models": ["muse"], "parent": "none"}, "not there"), ([], "no sense"), ({"text": "x", "models": 3}, "no sense")):
        r = lab.ask("/api/jobs", wish)
        assert r["status"] == 400 and why in r["error"], wish
    assert not lab.hub.jobs


def test_every_model_of_the_real_list_starts(tmp_path):
    """The start lines with a llama-server that only prints how it was called, and a curl that only writes what it was asked for."""
    home, engine = tmp_path / "home", tmp_path / "engine"
    for d in ("LLMs/servers", "LLMs/models/glimmer"):
        (home / d).mkdir(parents=True)
    for f in ("LLMs/servers/llm_key.txt", "LLMs/models/glimmer/Muse-IQ3_XXS.gguf", "LLMs/models/glimmer/mmproj-BF16.gguf", "LLMs/models/glimmer/dflash-x.gguf"):
        (home / f).write_text("k")
    engine.mkdir()
    for name, text in (("llama-server", '#!/bin/bash\n[ "$1" = --version ] && { echo version: test; exit; }\necho "ARGS $*"\n'),
                       ("curl", '#!/bin/bash\nwhile [ $# -gt 1 ]; do [ "$1" = -o ] && out="$2"; shift; done\necho "$1" > "$out"\n')):
        (engine / name).write_text(text)
        (engine / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("MODEL", "SIZE", "EYES", "REPO", "FILE", "ALIAS", "CTX", "TABLES", "GET", "PORT")} | {
        "HOME": str(home), "LLAMA": str(engine), "PATH": f"{engine}{os.pathsep}{os.environ['PATH']}"}
    with open(os.path.join(AGENTS, "phone", "models.json"), encoding="utf-8") as f:
        models = json.load(f)["models"]
    args = {}
    for key, m in models.items():
        if "start" in m:
            for _ in range(2):                                                 # the second time nothing is downloaded
                r = subprocess.run(["bash", "-c", m["start"]], cwd=AGENTS, env=env, capture_output=True, text=True, timeout=30)
            args[key] = next(x for x in r.stdout.splitlines() if x.startswith("ARGS"))
            assert f"--alias {m['alias']} " in args[key] and "--port 8081 " in args[key] and "Downloading" not in r.stdout, r.stdout + r.stderr
    assert "--mmproj" in args["muse"] and "--no-mmproj-offload" in args["muse"] and "-c 262144" in args["muse"]
    small = home / "LLMs/models/small"
    assert f"-m {small}/Ornith-1.5-9B-Q4_K_M.gguf --mmproj {small}/eyes_Ornith-1.5-9B-Q4_K_M.gguf --no-mmproj-offload " in args["ornith"] and "-c 131072 " in args["ornith"]
    assert {f.name: f.read_text().strip() for f in small.iterdir()} == {
        "Ornith-1.5-9B-Q4_K_M.gguf": "https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF/resolve/main/Ornith-1.5-9B-Q4_K_M.gguf",
        "eyes_Ornith-1.5-9B-Q4_K_M.gguf": "https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF/resolve/main/mmproj-Ornith-1.5-9B-BF16.gguf",
        "Qwen3.5-4B-Q8_0.gguf": "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q8_0.gguf",
        "eyes_Qwen3.5-4B-Q8_0.gguf": "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-BF16.gguf"}
    r = subprocess.run(["bash", "servers/pc/start_small.sh"], cwd=AGENTS, env=env, capture_output=True, text=True, timeout=30)       # as lora.sh starts it: nothing has changed there
    assert "--mmproj" not in r.stdout and "--alias small " in r.stdout and "-c 262144 " in r.stdout


def test_the_real_list_of_models_and_the_page():
    with open(os.path.join(AGENTS, "phone", "models.json"), encoding="utf-8") as f:
        both = json.load(f)
    assert list(both["models"])[0] == "muse" and all(m["name"] and m["about"] for m in both["models"].values())
    for m in both["models"].values():
        if "start" in m:
            script = re.search(r"bash (servers/pc/\w+\.sh)$", m["start"]).group(1)
            alias = re.search(r'--alias "?(?:\$\{ALIAS:-)?(\w+)', open(os.path.join(AGENTS, script), encoding="utf-8").read()).group(1)
            assert m["alias"] == (re.search(r"ALIAS=(\w+)", m["start"]) or [0, alias])[1]
    assert both["models"]["qwen"]["context"] == int(re.search(r"context=(\d+) +# Qwen", open(os.path.join(AGENTS, "exam.sh"), encoding="utf-8").read()).group(1))        # as in exam.sh
    for t in both["tests"].values():
        assert os.path.exists(os.path.join(AGENTS, re.match(r"python (evals/\w+\.py)", t["run"]).group(1)))
    with open(os.path.join(AGENTS, "phone", "page.html"), encoding="utf-8") as f:
        page = f.read()
    assert "http" not in page.replace("http-equiv", "") and "innerHTML" not in page                          # nothing from the internet, and no text of a model becomes part of the page
