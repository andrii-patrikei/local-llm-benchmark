"""Does the bigger file of Muse (Q4, 15.7 GB) write better programs than the small one (Q3)?

  python evals/q3_q4.py split               # Q4 only: where do its layers really sit, and how fast is it? About 3 minutes
  python evals/q3_q4.py split --ram 10      # the same, but 10 layers are forced into the DDR5 memory
  python evals/q3_q4.py exam                # first Q3, then Q4: 32 hard programs each, then the comparison
  python evals/q3_q4.py report              # only the comparison

q4.sh does the same and keeps the PC awake. Ctrl+C at any time, the same line goes on where it stopped.

The exam: islands and centres, the only two tasks in which Muse Q3 made mistakes on Dec 25 to 27 (24 of 32 right on medium, 16 of 16 in both other
tasks). C++ and Julia, 8 tries: 32 programs per file. All of them are new, also those of Q3, because the tasks were picked by its old mistakes. The same
limits for both: medium, 80 tool calls, 85,000 tokens for one chat, 3 chats at the same time. Q3 has its draft model on the card (it changes only the
speed, not the words that can come out), Q4 has no room for it. All three chats of Q4 share 196,608 tokens instead of 262,144, so that nearly all of it
fits on the card: three times 85,000 at the same moment would not fit, but only 1 of 275 chats of Muse was ever that long. Neither has eyes, these tasks draw nothing.

Rules, fixed on Dec 29 before the first run:
- Q3 comes first. With fewer than 5 wrong programs of 32 the exam is too easy to show a gain, and Q4 is not started.
- Q4 takes over the hard tasks only if luck alone would give such a gain in less than 5 of 100 cases (exact test, compared inside each task and
  language). With 24 right programs of Q3 that takes about 30 of Q4. A smaller real gain can stay unseen.
- If not, Q3 stays: it is faster and leaves room for the draft model.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, HERE]
import machine  # noqa: E402
import two_gpu as tg  # noqa: E402
from help_exam import luck  # noqa: E402

LINKS = os.path.join(AGENTS, "runs", "q3_q4")                                # the exam names its folder after the model file, so both get a name of their own here
NAMES = {"Q3": "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-against-Q4", "Q4": "Muse-Glimmer-1.5-30B-UD-Q4_K_XL-against-Q3"}
TASKS, TRIES, SLOTS = ["islands", "centres"], 8, 3
CTX = {"Q3": 262144, "Q4": 196608}                                            # tokens for all three chats together. With 262,144 six layers of Q4 had to go to the DDR5 (Dec 29)
EXAM = os.environ.get("EXAM", os.path.join(HERE, "help_exam.py"))
RESULTS = os.environ.get("RESULTS", os.path.join(AGENTS, "results", "evals"))


def server(which, key, ram=None):
    source, draft = tg.files() if which == "Q3" else (tg.BIG, None)
    if not source or not os.path.exists(source):
        raise SystemExit(f"The file of {which} is missing" + (". Get it with: bash two_gpu.sh get" if which == "Q4" else f" in {tg.MODELS}"))
    os.makedirs(LINKS, exist_ok=True)
    link = os.path.join(LINKS, NAMES[which] + ".gguf")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.abspath(source), link)
    layers = tg.layers_of(source)
    on_card = 99 if which == "Q3" else None if ram is None else layers + 1 - ram
    s = tg.Server(key, which, link, draft, on_card=on_card, slots=SLOTS, ctx=CTX[which])
    s.cmd[s.cmd.index("--host") + 1] = "0.0.0.0"                              # config.json may name the PC by its Tailscale address
    s.cmd += ["-lv", "4"]                                                     # only then the server writes where the layers are
    if on_card is None:
        s.cmd += ["--fit", "on", "--fit-target", "300"]                       # as many layers on the card as fit, 300 MiB stay free
    return s


def places(log):
    """({"offloaded": (on the card, all), "card_mib", "ram_mib"}) from the log of the server. The first model in the log is Muse, a draft model comes later."""
    with open(log, encoding="utf-8", errors="replace") as f:
        text = f.read()
    found = [(m.start(), int(m[1]), int(m[2])) for m in re.finditer(r"offloaded (\d+)/(\d+) layers to GPU", text)]
    if not found:
        return None
    # --fit loads the model several times without its weights, only the last time with the most layers is the real one
    most = max(n for _, _, n in found)
    start, on, everything = [x for x in found if x[2] == most][-1]
    after = [x[0] for x in found if x[0] > start]
    part = text[start:after[0] if after else None]
    mib = {"card": 0.0, "ram": 0.0}
    for name, size in re.findall(r"(\S+) model buffer size =\s*([\d.]+) MiB", part):
        mib["card" if name.startswith("CUDA") and "Host" not in name else "ram"] += float(size)
    return {"on_card": on, "layers": everything, "card_mib": round(mib["card"]), "ram_mib": round(mib["ram"])}


class Work:
    """How many processor cores a program keeps busy, and how busy the card is, while the block runs."""

    def __init__(self, pid):
        self.pid = pid

    def ticks(self):
        try:
            with open(f"/proc/{self.pid}/stat", encoding="utf-8") as f:
                part = f.read().rsplit(")", 1)[1].split()
            return int(part[11]) + int(part[12])
        except OSError:
            return 0

    def __enter__(self):
        self.t, self.n, self.gpu, self.done = time.time(), self.ticks(), [], threading.Event()
        self.th = threading.Thread(target=self.watch, daemon=True)
        self.th.start()
        return self

    def watch(self):
        while not self.done.wait(1):
            self.gpu += [x for x in tg.smi("utilization.gpu") if x is not None]

    def __exit__(self, *_):
        self.cores = (self.ticks() - self.n) / os.sysconf("SC_CLK_TCK") / max(time.time() - self.t, 0.1)
        self.done.set()
        self.th.join()
        self.busy = statistics.median(self.gpu) if self.gpu else None


def show_split(s, tokens):
    p = places(s.log)
    if p:
        ram = p["layers"] - p["on_card"]
        tg.say(f"\nWhere the model is, from the log of the server:\n   layers on the card      {p['on_card']} of {p['layers']} (the last step to a word counts as one)\n   layers in the DDR5      {ram}\n"
               f"   weights on the card     {p['card_mib']:,} MiB\n   weights in the DDR5     {p['ram_mib']:,} MiB" + ("  (the table of words always stays there)" if not ram else ""))
    else:
        tg.say(f"\nThis llama.cpp does not write where the layers are. Look into {s.log}")
    rows = []
    tg.say("\nWhat works while it writes:")
    for chats in (1, SLOTS):
        with Work(s.p.pid) as w:
            r = tg.measured(s, chats, tokens)
        tg.say(f"   processor: {w.cores:.1f} cores busy, card: {tg.show(w.busy)}% busy")
        rows.append({**r, "cores": round(w.cores, 1), "card_busy": w.busy})
    if p:
        tg.say("\n" + (f"So it is really split: {p['layers'] - p['on_card']} layers are worked out by the processor." if p["on_card"] < p["layers"] else
                       "So it is NOT split: the whole Q4 fits on this card, the processor has almost nothing to do.")
               + f" To compare, force more layers into the DDR5: bash q4.sh split --ram {min(10 + p['layers'] - p['on_card'], p['layers'] - 1)}")
    return {"places": p, "speed": rows}


def rows_of(which):
    path = os.path.join(RESULTS, f"help_v2_hard_{NAMES[which]}", "tries.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def right(r):
    return bool(r["test"]["solved"])


def write_programs(which, key):
    """True if all programs of this file are there."""
    tg.say(f"\n== {time.strftime('%H:%M')}  {which} writes {len(TASKS) * 2 * TRIES} programs")
    with server(which, key) as s:
        p = places(s.log)
        if p:
            tg.say(f"   {p['on_card']} of {p['layers']} layers on the card, {p['layers'] - p['on_card']} in the DDR5 memory")
        code = subprocess.run([sys.executable, EXAM, "--exam", "hard", "--ways", "short", "--steps", "80", "--context", "85000", "--tasks", *TASKS,
                               "--tries", str(TRIES), "--jobs", str(SLOTS)], env={**os.environ, "EFFORT": "medium"}).returncode
    return code == 0


def report():
    data = {w: rows_of(w) for w in NAMES}
    size = len(TASKS) * 2 * TRIES
    if not data["Q3"]:
        return "There are no results yet.\n"
    L = ["# Does the bigger file of Muse write better programs?", "", "Q3 (9.9 GB on the card) against Q4 (15.7 GB): the two hard tasks in which Q3 made mistakes, medium, checked by plain code. "
         "How it works and the rules: [q3_q4.py](../../evals/q3_q4.py)", "", "| | Q3 | Q4 |", "|---|---|---|"]

    def line(name, f):
        L.append(f"| {name} | " + " | ".join(str(f(data[w])) if data[w] else "not there yet" for w in NAMES) + " |")

    def share(choose=lambda r: True):
        return lambda R: f"{sum(right(r) for r in R if choose(r))} of {sum(map(choose, R))}"
    line("**Right programs**", share())
    for task in TASKS:
        for lang, name in (("cpp", "C++"), ("julia", "Julia")):
            line(f"{task}, {name}", share(lambda r, t=task, g=lang: r["task"] == t and r["lang"] == g))
    line("Finished, but wrong (a hidden mistake)", lambda R: sum(r["end"] == "finish" and not right(r) for r in R))
    line("Stopped by a limit", lambda R: sum(r["end"] != "finish" for r in R))
    line("Minutes for one program (middle)", lambda R: f"{statistics.median(r['seconds'] / 60 for r in R):.1f}")
    line("Tokens for one program (middle)", lambda R: f"{statistics.median(r['tokens'] for r in R):,.0f}")
    a, b = (sum(map(right, data[w])) for w in NAMES)
    L.append("")
    if len(data["Q3"]) >= size and size - a < 5:
        L.append(f"**Only {size - a} programs of Q3 were wrong: too easy to show a gain.** By the rule Q4 is not needed for this.")
    elif all(len(data[w]) >= size for w in NAMES):
        groups = []
        for task in TASKS:
            for lang in ("cpp", "julia"):
                four, three = ([right(r) for r in data[w] if r["task"] == task and r["lang"] == lang] for w in ("Q4", "Q3"))
                groups.append((len(four), sum(four), len(three), sum(three)))
        chance = luck(groups)
        L.append(f"**{'Q4 takes over the hard tasks' if b > a and chance < 0.05 else 'No gain that can be shown, Q3 stays'}: {b - a:+d} right programs of {size}, "
                 f"luck {'below 1' if chance < 0.01 else f'{100 * chance:.0f}'} in 100.**")
    else:
        L.append("Not finished, so no verdict yet.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["split", "exam", "report"])
    ap.add_argument("--ram", type=int, help="split: so many layers are forced into the DDR5 memory")
    ap.add_argument("--tokens", type=int, default=600, help="split: tokens per answer")
    a = ap.parse_args()
    if a.what == "report":
        return print(report())
    os.makedirs(tg.RUNS, exist_ok=True)
    for port in (tg.PORT, tg.PORT2):
        if tg.healthy(port):
            raise SystemExit(f"A model is already running on port {port}. Stop it first: Ctrl+C in its window")
    from llm import load_config
    key = load_config()["_key"]
    try:
        if a.what == "split":
            with server("Q4", key, a.ram) as s:
                show_split(s, a.tokens)
            return
        ok = write_programs("Q3", key)
        if ok and len(TASKS) * 2 * TRIES - sum(map(right, rows_of("Q3"))) >= 5:
            ok = write_programs("Q4", key)
        text = report()
        with open(os.path.join(os.path.dirname(RESULTS), "bench", "q3_q4.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        tg.say("\n" + text)
        if not ok:
            sys.exit(1)
    except RuntimeError as e:
        raise SystemExit(f"\n{e}") from None
    except KeyboardInterrupt:
        tg.say("\nStopped. The same line goes on where it stopped.")
        sys.exit(1)
    finally:
        for p in list(tg.RUNNING):
            tg.stop(p)


if __name__ == "__main__":
    main()
