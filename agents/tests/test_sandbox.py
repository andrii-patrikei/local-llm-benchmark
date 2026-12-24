"""The sandbox: the command it builds, and (where bubblewrap works) what it blocks."""
import os
import sys

import pytest

import sandbox


def test_no_sandbox_runs_the_command_as_is(tmp_path):
    cmd, env = sandbox.wrap(["python", "t.py"], str(tmp_path), "none", env={"A": "1"})
    assert cmd == ["python", "t.py"] and env["A"] == "1"


def test_bwrap_command_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "_paths_to_show", lambda: ["/home/me/.venv"])
    secret_env = {"PATH": "/usr/bin", "LLM_API_KEY": "secret", "AWS_SECRET": "x"}
    cmd, env = sandbox.wrap([sys.executable, "t.py"], str(tmp_path), "bwrap", env=secret_env)
    s = " ".join(cmd)
    assert cmd[0] == "bwrap" and "--unshare-all" in cmd and "--die-with-parent" in cmd
    assert "--ro-bind / /" in s                          # system read-only
    assert f"--bind {os.path.realpath(tmp_path)} {os.path.realpath(tmp_path)}" in s
    assert "--tmpfs /home" in s or not os.path.isdir("/home")
    assert "--ro-bind /home/me/.venv /home/me/.venv" in s
    assert cmd.index("--tmpfs") < cmd.index("--bind")    # hide first, then show the run folder
    assert "LLM_API_KEY" not in env and "AWS_SECRET" not in env   # no secrets inside
    assert env["HOME"] == os.path.realpath(tmp_path) and env["MPLBACKEND"] == "Agg"


def test_folders_of_the_program_can_be_hidden(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "HIDE", set())
    monkeypatch.setattr(sandbox, "HIDDEN_DIRS", [os.path.realpath(tmp_path)])
    folders = [tmp_path / "agents", tmp_path / "packages"]
    for f in folders:
        f.mkdir()
    monkeypatch.setattr(sys, "path", [str(f) for f in folders])
    assert set(map(os.path.realpath, folders)) <= set(sandbox._paths_to_show())
    sandbox.resolve_mode("none", hide=[folders[0]])
    assert os.path.realpath(folders[0]) not in sandbox._paths_to_show() and os.path.realpath(folders[1]) in sandbox._paths_to_show()


def test_memory_limit(tmp_path):
    if os.name != "posix":
        pytest.skip("memory limit is POSIX only")
    rc, out, err = sandbox.run([sys.executable, "-c", "b = bytearray(2 * 1024**3); print('ALLOCATED')"],
                               str(tmp_path), "none", timeout=60, max_gb=1)
    assert "ALLOCATED" not in out and "MemoryError" in err


def test_timeout(tmp_path):
    rc, out, err = sandbox.run([sys.executable, "-c", "import time; time.sleep(5)"],
                               str(tmp_path), "none", timeout=1)
    assert rc is None and "TIMEOUT" in err


@pytest.mark.skipif(not sandbox.bwrap_available(), reason="bubblewrap not usable here")
def test_bwrap_blocks_what_it_should(tmp_path):
    key = tmp_path.parent / "fake_key.txt"
    key.write_text("secret")
    d = tmp_path / "run"
    d.mkdir()
    (d / "t.py").write_text(sandbox.SELF_TEST)
    rc, out, err = sandbox.run([sys.executable, "t.py", str(key)], str(d), "bwrap", timeout=60)
    assert "write in run folder: allowed" in out
    assert "(bad)" not in out, out
    # The script may "write next to the run folder" inside its private view (a tmpfs that
    # vanishes); what matters is that nothing appears on the real disk.
    assert not (tmp_path / "outside.txt").exists(), "a write escaped the sandbox"
    assert (d / "inside.txt").exists()                  # writes in the run folder do persist
