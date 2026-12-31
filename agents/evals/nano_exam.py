"""Can Nano (NemoChonk 95B on the laptop) be the independent second voice next to Muse?

  python evals/nano_exam.py check       # about 5 minutes: does the laptop answer, do its tool calls work, how fast is it?
  python evals/nano_exam.py exam        # islands and centres in C++, up to 4 tries each
  python evals/nano_exam.py report      # only the comparison

nano.sh does the same and keeps the PC awake. Ctrl+C at any time, the same line goes on where it stopped.

Why: if two programs of Muse differ, plain code sees it. If Muse misreads the task in both, nothing sees it. That has happened: 3 of its 24 islands
programs on medium gave the same wrong total, 318,090,417 (the number of water points instead of the sum of their counts). So the second voice has to
come from another model. It never sees a program of Muse, it gets only the task.

The exam is the one that Muse and Qwen have taken on Dec 27: the same two tasks, C++, four tries, 80 tool calls, 85,000 tokens for one chat, the same
test by plain code (help_exam.py). Muse had 6 of 8, Qwen 1 of 8. Different is only what belongs to the model: Nano knows no "medium", it gets "high", its
normal setting, and the server on the laptop ends its thinking after 8,192 tokens for one answer.

Rules, fixed on Dec 29 before the first run:
- Nano gets the job with at least 6 of 8 right programs, and only if 318,090,417 never comes out.
- As soon as that cannot be reached any more (3 wrong programs, or that number), the exam ends early.
- What it cannot show: Muse makes this mistake in about 1 of 8 islands programs. Four islands programs of Nano without it are no proof that Nano reads
  more carefully. They show that it can do the work. Whether it helps, only real use shows.

The model runs on the laptop, its programs run in the sandbox of the PC with 4 threads and low priority. So it can run next to an exam of Muse.
"""
import argparse
import json
import os
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, HERE]
import help_exam  # noqa: E402
import step6_ideas  # noqa: E402

ROLE, NAME, EFFORT = "nemochonk", "NemoChonk-95B-UD-IQ3_XXS", "high"
TASKS, TRIES, STEPS, CONTEXT = ["islands", "centres"], 4, 80, 85000
NEED, MISREAD = 6, 318090417
ROOM = 100000                                                  # tokens the server needs for one chat of 85,000 and the answer that comes on top
SIZE = len(TASKS) * TRIES
OTHERS = {"Muse": "help_v2_hard_Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS", "Qwen": "help_v2_hard_Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS"}
old_make_model = step6_ideas.make_model


def make_model(cfg, role, thinking=None):
    """The model of config.json with the settings of this exam, more patience, and a name instead of the path on the laptop."""
    model = old_make_model(cfg, role, thinking)
    model.extra_body.setdefault("chat_template_kwargs", {})["reasoning_effort"] = EFFORT
    model.client = model.client.with_options(timeout=3600)     # 24,576 tokens at 16 a second are 26 minutes
    ask = model.server_info

    def server_info():
        info = ask()
        return info if "error" in info else {**info, "model_path": NAME + ".gguf"}
    model.server_info = server_info
    return model


def connect():
    from llm import load_config
    cfg = load_config()
    if ROLE not in cfg:
        raise SystemExit(f'config.json has no "{ROLE}" part. Copy it from config.pc.example.json and put in the address of the laptop.')
    model = make_model(cfg, ROLE)
    info = model.server_info()
    if "error" in info:
        raise SystemExit(f"The laptop does not answer ({info['error']}).\nIs start_nano_coder.bat running there, is it done with loading, and is Tailscale on?")
    if (info["n_ctx"] or 0) < ROOM:
        raise SystemExit(f"The server on the laptop has room for only {info['n_ctx']} tokens. Close it and start start_nano_coder.bat, not start_nemochonk.bat.")
    return model


def check():
    import sandbox
    from builder import Workshop, build
    model = connect()
    print("The laptop answers. Now a very small task, to see if its tool calls work ...", flush=True)
    mode, _ = sandbox.resolve_mode("auto", hide=(AGENTS, HERE))
    if mode != "bwrap":
        raise SystemExit("This needs the sandbox: sudo apt install bubblewrap")
    with tempfile.TemporaryDirectory() as t:
        work = os.path.join(t, "work")
        os.makedirs(work)
        r = build(model, help_exam.instructions("short"), "Write sum.cpp. It adds the squares of all whole numbers from 1 to 1000 and writes the result, only the number, to sum.txt. Compile it with g++ and run it.",
                  Workshop(work, mode, timeout=60, eyes=False), os.path.join(t, "transcript.md"), max_steps=12, max_context=20000, max_tokens=12000)
        path = os.path.join(work, "sum.txt")
        said = open(path, encoding="utf-8").read().strip() if os.path.exists(path) else "no file"
        with open(os.path.join(t, "transcript.md"), encoding="utf-8") as f:
            text = f.read()
    print(f"{r['steps']} tool calls, {r['tokens']:,} tokens, {r['seconds'] / 60:.1f} minutes, {r['tokens'] / max(r['model_seconds'], 0.1):.1f} tokens per second with reading")
    if said == "333833500":
        return print("Right. Nano is ready: bash nano.sh")
    print(f"NOT right: {said}, it should be 333833500. The end of the chat:\n\n{text[-2500:]}")
    sys.exit(1)


def rows_of(folder):
    path = os.path.join(help_exam.RESULTS, folder, "tries.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f]
    return [r for r in rows if r["way"] == "short" and r["lang"] == "cpp" and r["task"] in TASKS and r["try"] <= TRIES]


def right(r):
    return bool(r["test"]["solved"])


def misread(r):
    return (r["test"].get("numbers") or {}).get("total") == MISREAD


def nano():
    return rows_of(f"help_v{help_exam.VERSION}_hard_{NAME}_{EFFORT}")


def lost(rows):
    return sum(not right(r) for r in rows) > SIZE - NEED or any(map(misread, rows))


def report():
    data = {"Nano": nano(), **{k: rows_of(v) for k, v in OTHERS.items()}}
    rows = data["Nano"]
    if not rows:
        return "There are no results of Nano yet.\n"
    L = ["# Can Nano be the independent second voice?", "", "Islands and centres in C++, the same exam for all three, checked by plain code. How it works and the rules: [nano_exam.py](../../evals/nano_exam.py)", "",
         "| | " + " | ".join(data) + " |", "|---|" + "---|" * len(data)]

    def line(name, f):
        L.append(f"| {name} | " + " | ".join(str(f(R)) if R else "-" for R in data.values()) + " |")
    line("**Right programs**", lambda R: f"{sum(map(right, R))} of {len(R)}")
    for task in TASKS:
        line(task, lambda R, t=task: f"{sum(right(r) for r in R if r['task'] == t)} of {sum(r['task'] == t for r in R)}")
    line("The number of the misreading", lambda R: sum(map(misread, R)))
    line("Stopped by a limit", lambda R: sum(r["end"] != "finish" for r in R))
    line("Minutes for one program (middle)", lambda R: f"{statistics.median(r['seconds'] / 60 for r in R):.0f}")
    line("Tokens for one program (middle)", lambda R: f"{statistics.median(r['tokens'] for r in R):,.0f}")
    L += ["", "What went wrong for Nano:", ""]
    L += [f"- {r['name']}: " + ("; ".join(f"{k}: {v}" for k, v in r["test"]["checks"].items() if v is not True)).replace("\n", " ")[:250] for r in rows if not right(r)] or ["- nothing"]
    good = sum(map(right, rows))
    L.append("")
    if any(map(misread, rows)):
        L.append("**Nano has misread the task just like Muse. By the rule it does not get the job.**")
    elif lost(rows):
        L.append(f"**{len(rows) - good} wrong programs: {NEED} of {SIZE} cannot be reached any more. By the rule Nano does not get the job.**")
    elif len(rows) < SIZE:
        L.append(f"Not finished, {SIZE - len(rows)} programs are missing, so no verdict yet.")
    else:
        L.append(f"**{good} of {SIZE} right and the misreading never came: by the rule Nano gets the job.** Four islands programs are no proof that it reads more carefully than Muse.")
    return "\n".join(L) + "\n"


def exam():
    connect()
    step6_ideas.make_model = make_model
    os.environ["EFFORT"] = EFFORT                              # only the name of the folder and the record
    for k in range(1, TRIES + 1):
        if lost(nano()):
            break
        print(f"\n== {time.strftime('%H:%M')}  Round {k} of {TRIES}: " + " and ".join(TASKS), flush=True)
        sys.argv = ["help_exam.py", "--role", ROLE, "--exam", "hard", "--ways", "short", "--steps", str(STEPS), "--context", str(CONTEXT), "--tasks", *TASKS,
                    "--languages", "cpp", "--tries", str(k), "--jobs", "1"]
        help_exam.main()
    text = report()
    os.makedirs(os.path.join(AGENTS, "results", "bench"), exist_ok=True)
    with open(os.path.join(AGENTS, "results", "bench", "nano_exam.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("\n" + "=" * 60 + "\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["check", "exam", "report"])
    what = ap.parse_args().what
    try:
        print(report()) if what == "report" else check() if what == "check" else exam()
    except RuntimeError as e:
        raise SystemExit(f"\nThe laptop has stopped answering: {str(e)[:300]}") from None
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. The same line goes on where it stopped.") from None
