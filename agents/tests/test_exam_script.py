"""exam.sh: starts the right model, waits for it, gives it the exam, stops it again. With a stand-in for llama-server."""
import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from conftest import AGENTS

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="shell script for the PC")
SERVER = """#!{python}
import http.server, json, sys, time
if "--version" in sys.argv:
    sys.exit(print("version: test", file=sys.stderr))
print("started with", *sys.argv[1:], flush=True)
if "{dies}" in " ".join(sys.argv):
    sys.exit("out of memory")
ready = time.time() + 1.5                                    # it loads for a while
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        ok = time.time() > ready
        body = json.dumps({{"model_path": sys.argv[sys.argv.index("-m") + 1]}} if self.path == "/props" else {{}} if self.path == "/health" else []).encode()
        self.send_response(200 if ok else 503); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
"""
EXAM = """import subprocess, sys, time
now = subprocess.run([sys.executable, "lora/server.py"], capture_output=True, text=True).stdout.strip()
print("EXAM of", now.split("/")[-1], sys.argv[1:], flush=True)
if "--slow" in sys.argv:
    time.sleep(60)
sys.exit("--fail" in sys.argv)
"""


@pytest.fixture
def pc(tmp_path):
    """A home folder with a key, the model files and a llama-server that only pretends."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    for d in ("LLMs/servers", "LLMs/models/glimmer", "engine"):
        (tmp_path / d).mkdir(parents=True)
    for f in ("LLMs/servers/llm_key.txt", "LLMs/models/glimmer/Muse-IQ3_XXS.gguf", "LLMs/models/glimmer/mmproj-BF16.gguf", "LLMs/models/glimmer/dflash-x.gguf"):
        (tmp_path / f).write_text("k")
    (tmp_path / "config.json").write_text(json.dumps({r: {"url": f"http://127.0.0.1:{port}/v1", "model": r} for r in ("researcher", "coder")} | {"api_key": "k"}))
    (tmp_path / "exam.py").write_text(EXAM)

    def start(*args, dies="nothing", review="", hard="", libs="", script="exam.sh"):
        server = tmp_path / "engine" / "llama-server"
        server.write_text(SERVER.format(python=sys.executable, dies=dies))
        server.chmod(0o755)
        env = dict(os.environ, HOME=str(tmp_path), PORT=str(port), LLAMA=str(tmp_path / "engine"), AGENTS_CONFIG=str(tmp_path / "config.json"), EXAM=str(tmp_path / "exam.py"), REVIEW=review, HARD=hard, HELP=libs, PAIR=str(tmp_path / "exam.py"), LINES_EXAM=str(tmp_path / "exam.py"),
                   PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"], PYTHONPATH=AGENTS)
        env.pop("LLM_API_KEY", None)
        return subprocess.Popen(["bash", os.path.join(AGENTS, script), *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

    def free():
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) != 0
    start.free = free
    yield start


def log(who):
    with open(os.path.join(AGENTS, "runs", f"{who}_server.log"), encoding="utf-8") as f:
        return f.read()


def test_both_models_one_after_the_other(pc):
    p = pc("both", "--tries", "1")
    out = p.communicate(timeout=90)[0]
    assert p.returncode == 0 and pc.free(), out
    muse, qwen = [x for x in out.splitlines() if x.startswith("EXAM")]
    assert muse == "EXAM of Muse-IQ3_XXS.gguf ['--context', '60000', '--tries', '1']" and qwen.startswith("EXAM of Qwen4-35B-A3B") and qwen.endswith("['--context', '85000', '--tries', '1']")
    assert "--mmproj" in log("muse") and "--no-mmproj-offload" in log("muse") and "--parallel 3 " in log("muse") and "-c 196608" in log("muse")
    assert "--spec-type none" in log("qwen")


def test_the_review_exam_uses_the_other_program(pc, tmp_path):
    (tmp_path / "review.py").write_text(EXAM.replace("EXAM of", "REVIEW by"))
    p = pc("review", review=str(tmp_path / "review.py"))
    out = p.communicate(timeout=90)[0]
    assert p.returncode == 0 and [x.split("-")[0] for x in out.splitlines() if x.startswith("REVIEW")] == ["REVIEW by Muse", "REVIEW by Qwen4"] and "EXAM" not in out, out
    p = pc("review", "check", review=str(tmp_path / "review.py"))
    assert "REVIEW by  ['--check']" in p.communicate(timeout=60)[0]
    out = pc("review", "qwen", "--limit", "2", review=str(tmp_path / "review.py")).communicate(timeout=60)[0]
    assert "Muse" not in out and "['--context', '85000', '--limit', '2']" in out


def test_the_hard_exam_has_its_own_program(pc, tmp_path):
    (tmp_path / "hard.py").write_text(EXAM.replace("EXAM of", "HARD for"))
    p = pc("hard", hard=str(tmp_path / "hard.py"))
    out = p.communicate(timeout=90)[0]
    assert p.returncode == 0 and [x.split("-")[0] for x in out.splitlines() if x.startswith("HARD")] == ["HARD for Muse", "HARD for Qwen4"] and "EXAM" not in out, out      # Muse first, it writes
    assert "HARD for  ['--check', '--tasks', 'centres']" in pc("hard", "check", "--tasks", "centres", hard=str(tmp_path / "hard.py")).communicate(timeout=60)[0]
    out = pc("hard", "muse", hard=str(tmp_path / "hard.py")).communicate(timeout=60)[0]
    assert "Qwen" not in out and "['--context', '60000']" in out


def test_the_libraries_first_easy_then_hard(pc, tmp_path, monkeypatch):
    (tmp_path / "libs.py").write_text(EXAM.replace("EXAM of", "LIBS for"))
    for kind, exam in (("easy", "'code', '--ways', 'short', 'short_library', '--steps', '80'"), ("hard", "'hard', '--ways', 'short', 'short_library', '--steps', '80', '--tasks', 'deepzoom', 'islands', 'centres', 'doubling', '--tries', '4'")):
        out = pc("libs", kind, "--jobs", "2", libs=str(tmp_path / "libs.py")).communicate(timeout=60)[0]
        assert f"LIBS for Muse-IQ3_XXS.gguf ['--context', '85000', '--exam', {exam}, '--jobs', '2']" in out and "Qwen" not in out, out
    monkeypatch.setenv("EFFORT", "high")
    out = pc("libs", "hard", "--ways", "short", libs=str(tmp_path / "libs.py")).communicate(timeout=60)[0]
    assert "'--tries', '4', '--ways', 'short']" in out and "--reasoning-effort high" in log("muse"), out          # the last --ways counts, the server gets the effort
    assert "LIBS for  ['--check']" in pc("libs", "check", libs=str(tmp_path / "libs.py")).communicate(timeout=60)[0]
    p = pc("libs", libs=str(tmp_path / "libs.py"))
    assert "bash exam.sh libs easy" in p.communicate(timeout=60)[0] and p.returncode == 1


def test_the_real_test(pc, tmp_path, monkeypatch):
    (tmp_path / "real.py").write_text(EXAM.replace("EXAM of", "REAL for"))
    monkeypatch.setenv("REAL", str(tmp_path / "real.py"))
    out = pc("real", "--tries", "1").communicate(timeout=60)[0]
    assert "REAL for Muse-IQ3_XXS.gguf ['--context', '85000', '--tries', '1']" in out and "Qwen" not in out and "-c 262144" in log("muse"), out
    assert "REAL for  ['--check']" in pc("real", "check").communicate(timeout=60)[0]


def test_the_three_lines_and_the_pair(pc):
    out = pc("lines", "muse").communicate(timeout=60)[0]
    assert "EXAM of Muse-IQ3_XXS.gguf ['--context', '85000']" in out and "-c 262144" in log("muse"), out
    task = os.path.join(AGENTS, "examples", "precision.md")
    p = pc(os.path.relpath(task), "--languages", "julia", "r", script="pair.sh")
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 0 and f"EXAM of Muse-IQ3_XXS.gguf ['--context', '85000', '{task}', '--languages', 'julia', 'r']" in out and "-c 262144" in log("muse") and pc.free(), out


def test_ctrl_c_stops_the_model_too(pc):
    p = pc("both", "--slow")
    while not p.stdout.readline().startswith("EXAM"):
        assert p.poll() is None
    assert not pc.free()
    os.killpg(p.pid, signal.SIGINT)                                             # what Ctrl+C in the terminal does
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 130 and "EXAM" not in out and pc.free(), out        # and it does not go on with Qwen


def test_a_model_that_cannot_start_and_one_that_is_running(pc):
    p = pc("muse", dies="--alias glimmer")
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 1 and "muse did not start" in out and "out of memory" in out and "EXAM" not in out
    first = pc("qwen", "--slow")
    while not first.stdout.readline().startswith("EXAM"):
        assert first.poll() is None
    out = pc("muse").communicate(timeout=60)[0]
    assert "A model is already running: Qwen4" in out and "EXAM" not in out and not pc.free()
    os.killpg(first.pid, signal.SIGINT)
    first.communicate(timeout=60)
    p = pc("muse", "--fail")
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 1 and "EXAM of Muse" in out and pc.free()
    time.sleep(0.1)


def test_check_needs_no_model_and_help(pc):
    p = pc("check")
    assert "EXAM of  ['--check']" in p.communicate(timeout=60)[0] and p.returncode == 0
    p = pc()
    assert "bash exam.sh both" in p.communicate(timeout=60)[0] and p.returncode == 1
