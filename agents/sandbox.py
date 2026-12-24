"""Run model-written scripts in a sandbox (bubblewrap, Linux only).

The same idea as Unsloth Studio's "high" sandbox on Linux: the script sees the
real system READ-ONLY (so every installed package works: numpy, matplotlib,
llm_tools, R, Julia), but:
  - it can write only inside its run folder (plus a private, empty /tmp),
  - /home, /root, /mnt and /media are hidden (no keys, no personal files);
    only the Python environment and packages it needs are shown again, read-only,
  - it has no network,
  - memory is capped (default 3 GB, like `ulimit -v 3000000`),
  - it dies when the agent stops.

On Windows (or without bubblewrap) the mode "auto" falls back to running the
script directly, with a warning; that is NOT a sandbox.

Install on Ubuntu:   sudo apt install bubblewrap
Self-test:           python sandbox.py
"""
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HIDDEN_DIRS = ["/home", "/root", "/mnt", "/media", "/run/user", "/srv"]
HIDE = set()                              # folders that stay hidden although Python uses them (labels, earlier results)


def bwrap_available():
    if platform.system() != "Linux" or not shutil.which("bwrap"):
        return False
    try:
        r = subprocess.run(["bwrap", "--ro-bind", "/", "/", "--dev", "/dev",
                            "--unshare-all", "--die-with-parent", "true"],
                           capture_output=True, timeout=10)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def resolve_mode(mode, hide=()):
    """'auto' -> 'bwrap' if it works, else 'none'. Returns (mode, note).
    hide: folders of this program that the scripts must not see. Without it they can read them."""
    HIDE.update(os.path.realpath(p) for p in hide)
    if mode == "none":
        return "none", "no sandbox (scripts run as your user)"
    ok = bwrap_available()
    if mode == "bwrap" and not ok:
        raise SystemExit("bubblewrap is not usable here. On Ubuntu: sudo apt install bubblewrap "
                         "(and run on the PC, not on Windows). Or use --sandbox none.")
    if ok:
        return "bwrap", "bubblewrap: read-only system, writes only in the run folder, no network"
    return "none", "WARNING: bubblewrap not available, scripts run WITHOUT a sandbox"


def _paths_to_show():
    """Folders under a hidden dir that Python needs (venv, user site-packages)."""
    keep = set()
    cands = [sys.prefix, sys.base_prefix, os.path.dirname(os.path.realpath(sys.executable))]
    cands += [p for p in sys.path if p]
    try:
        import llm_tools                       # the plot-checking helpers, if installed
        cands.append(os.path.dirname(os.path.dirname(os.path.realpath(llm_tools.__file__))))
    except ImportError:
        pass
    for p in cands:
        p = os.path.realpath(p)
        if p not in HIDE and os.path.exists(p) and any(p == h or p.startswith(h + "/") for h in HIDDEN_DIRS):
            keep.add(p)
    # drop paths already inside another kept path
    return sorted(p for p in keep if not any(p != q and p.startswith(q + "/") for q in keep))


def wrap(argv, run_dir, mode, env=None):
    """Return (argv, env) to run argv inside the sandbox with run_dir as the working folder."""
    env = dict(env or os.environ)
    if mode != "bwrap":
        return argv, env
    run_dir = os.path.realpath(run_dir)
    cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
           "--tmpfs", "/tmp"]
    for d in HIDDEN_DIRS:
        if os.path.isdir(d):
            cmd += ["--tmpfs", d]
    for p in _paths_to_show():
        cmd += ["--ro-bind", p, p]
    cmd += ["--bind", run_dir, run_dir, "--chdir", run_dir,
            "--unshare-all", "--die-with-parent", "--new-session"]
    # environment: nothing secret, HOME inside the run folder, plots without a screen
    keep_vars = ("PATH", "LANG", "LC_ALL", "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE",
                 "PYTHONPATH", "VIRTUAL_ENV", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "SOM_THREADS", "JULIA_NUM_THREADS")
    new_env = {k: env[k] for k in keep_vars if k in env}
    new_env.update(HOME=run_dir, MPLBACKEND="Agg", MPLCONFIGDIR=os.path.join(run_dir, "tmp", "mpl"),
                   OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "2"),
                   OPENBLAS_NUM_THREADS=env.get("OPENBLAS_NUM_THREADS", "2"),
                   MKL_NUM_THREADS=env.get("MKL_NUM_THREADS", "2"))
    return cmd + ["--"] + argv, new_env


def memory_limit(max_gb, niceness=10):
    """preexec_fn for subprocess (Linux/macOS only): cap the address space and run at
    lower CPU priority, so the model server (which also uses the CPU for MoE experts
    kept in RAM) is not slowed down by the agents' scripts."""
    if os.name != "posix" or (not max_gb and not niceness):
        return None

    def _limit():
        import resource
        if max_gb:
            b = int(max_gb * 1024 ** 3)
            resource.setrlimit(resource.RLIMIT_AS, (b, b))
        if niceness:
            os.nice(niceness)
    return _limit


RUNNING = set()                                   # the scripts that run at this moment


def kill(p):
    """Stop a script and everything it has started."""
    try:
        os.killpg(p.pid, signal.SIGKILL) if os.name == "posix" else p.kill()
    except (ProcessLookupError, PermissionError):
        pass                                      # it was already gone


def stop_all():
    """For a program that has to end at once."""
    for p in list(RUNNING):
        kill(p)


def ram_used(pid):
    """Memory of a process and of everything it has started, in MB. Shared pages count once (Pss)."""
    parent = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat", encoding="utf-8", errors="replace") as f:
                    parent[int(d)] = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError):
                pass                              # it has just ended
    tree, new = {pid}, {pid}
    while new:
        new = {c for c, p in parent.items() if p in new} - tree
        tree |= new
    kb = 0
    for p in tree:
        for name, word in (("smaps_rollup", "Pss:"), ("status", "VmRSS:")):       # the second one if the first may not be read
            try:
                with open(f"/proc/{p}/{name}", encoding="utf-8") as f:
                    kb += next(int(x.split()[1]) for x in f if x.startswith(word))
                break
            except (OSError, StopIteration):
                pass
    return kb / 1024


def _guard(p, ram_gb, info, end):
    """Notes the largest memory of a script, and stops it when it takes more than ram_gb."""
    while not end.wait(0.1):
        mb = ram_used(p.pid)
        if mb > info["peak_mb"]:                  # what processes share is counted twice when one of them starts or ends just now: look again
            info["peak_mb"] = max(info["peak_mb"], round(sorted((mb, ram_used(p.pid), ram_used(p.pid)))[1], 1))
        if info["peak_mb"] > ram_gb * 1024:
            info["too_big"] = True
            return kill(p)


def run(argv, run_dir, mode, timeout, env=None, max_gb=3, niceness=10, ram_gb=None, info=None):
    """Run argv in run_dir (sandboxed if mode == 'bwrap'). Returns (returncode, stdout, stderr).

    The script has its own session: Ctrl+C in the terminal stops the program that started it, not
    the script, so step 10 can finish the ideas in work.

    max_gb limits the addresses that every process may reserve. Julia reserves many more than it uses, so for
    other languages take max_gb=None and ram_gb: the memory that all processes together really use (Linux).
    info, a dict, gets seconds and peak_mb (measured ten times a second)."""
    info = {} if info is None else info
    info.update(seconds=0.0, peak_mb=0.0)
    cmd, env = wrap(argv, run_dir, mode, env)
    env.setdefault("OMP_NUM_THREADS", "2")        # also without the sandbox
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    p = subprocess.Popen(cmd, cwd=run_dir, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace", preexec_fn=memory_limit(max_gb, niceness),
                         start_new_session=True)
    RUNNING.add(p)
    start, end = time.time(), threading.Event()
    if ram_gb and os.path.isdir("/proc/self"):
        threading.Thread(target=_guard, args=(p, ram_gb, info, end), daemon=True).start()
    try:
        out, err = p.communicate(timeout=timeout)
        if info.get("too_big"):
            return None, out, err + f"\nSTOPPED: it used more than {ram_gb} GB of memory"
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        kill(p)
        return None, p.communicate()[0] or "", f"TIMEOUT: stopped after {timeout} s"
    except BaseException:
        kill(p)
        p.wait()
        raise
    finally:
        end.set()
        info["seconds"] = round(time.time() - start, 2)
        RUNNING.discard(p)


# ---------------------------------------------------------------- self-test
SELF_TEST = r'''
import os, socket, sys
def check(name, fn):
    try:
        r = fn(); print(f"{name}: {r}")
    except Exception as e:
        print(f"{name}: blocked ({type(e).__name__})")
open("inside.txt", "w").write("ok")
check("write in run folder", lambda: "allowed" if os.path.exists("inside.txt") else "FAILED")
check("read the API key file", lambda: "READABLE (bad)" if open(sys.argv[1]).read() else "empty")
check("list /home", lambda: os.listdir("/home") or "empty (hidden)")
check("write to /etc", lambda: open("/etc/sandbox_test", "w") and "WRITABLE (bad)")
check("write next to the run folder", lambda: open("../outside.txt", "w") and
      "written inside the sandbox view only; the real-disk check below decides")
check("network", lambda: socket.create_connection(("1.1.1.1", 53), timeout=3) and "OPEN (bad)")
check("numpy", lambda: __import__("numpy").__version__)
check("matplotlib", lambda: __import__("matplotlib").__version__)
check("llm_tools", lambda: __import__("llm_tools").__name__ + " ok")
check("4 GB of memory", lambda: len(bytearray(4 * 1024**3)) and "ALLOWED (limit not working)")
'''

if __name__ == "__main__":
    mode, note = resolve_mode("auto")
    print(f"mode: {mode}  ({note})")
    key = os.path.realpath(os.path.expanduser(
        sys.argv[1] if len(sys.argv) > 1 else "~/LLMs/servers/llm_key.txt"))
    print(f"key file used for the test: {key} (exists outside: {os.path.exists(os.path.expanduser(key))})")
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    os.makedirs(base, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sandbox_test_", dir=base) as d:
        with open(os.path.join(d, "t.py"), "w") as f:
            f.write(SELF_TEST)
        rc, out, err = run([sys.executable, "t.py", key], d, mode, timeout=60)
        print(out.strip())
        if err.strip():
            print("--- stderr ---\n" + err.strip()[-1500:])
        leaked = os.path.exists(os.path.join(base, "outside.txt"))
        print("outside.txt on the REAL disk next to the run folder:",
              "YES (bad)" if leaked else "no (blocked)")
