"""How fast is Nano (NemoChonk 95B, the 34 GB file of ISTA) on the PC, and does its draft helper (MTP, 3.5 GB) make it faster? About 15 minutes.

  python evals/nano_speed.py

First without the helper, then with it, if the file is there. The helper takes room on the card, so more of Nano has to go to the DDR5: it can also get
slower. Same room as Muse: 3 chats, 262,144 tokens for all of them together, effort high. It needs the whole card and about 22 GB of free DDR5.
Result: results/bench/nano_speed.md. Needs evals/two_gpu.py and evals/q3_q4.py
"""
import os
import time

import q3_q4
import two_gpu as tg

DIR = os.environ.get("NANO_DIR", f"{tg.HOME}/LLMs/models/nemochonk")
FILE = os.path.join(DIR, "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf")
HELPER = os.path.join(DIR, "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
NEED = float(os.environ.get("NEED_GB", 22))                                # GB of DDR5 that have to be free
TEST = bool(os.environ.get("NANO_TEST"))                                   # stand-in files


def there(path, gb):
    return os.path.exists(path) and (TEST or os.path.getsize(path) >= gb * 1e9)


def server(key, helper, room):
    """room: MiB that stay free on the card."""
    s = tg.Server(key, "nano with helper" if helper else "nano", FILE, on_card=None, slots=3, ctx=262144)
    s.log = os.path.join(tg.RUNS, f"server_nano{'_helper' if helper else ''}.log")
    s.cmd[s.cmd.index("--reasoning-effort") + 1] = "high"                  # it knows no medium
    s.cmd += ["-lv", "4", "--fit", "on", "--fit-target", str(room), "--cache-ram", "0", "--ctx-checkpoints", "5"]
    if helper:
        s.cmd += ["--model-draft", HELPER, "-ngld", "99", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    return s


def measure(s):
    with s:
        one, three = tg.measured(s, 1, 500), tg.measured(s, 3, 500)
        tg.say("   now one chat that has to read a long text first ...")
        long = s.ask(1, 300, 20000)
        tg.say(f"   reads {long['prompt_tps']:,.0f} t/s, then writes {long['per_chat_gen_tps']} t/s")
        return {"one": one, "three": three, "long": long, "places": q3_q4.places(s.log)}


def table(R):
    L = ["# Nano (ISTA IQ2_S, 34 GB) on the PC", "", time.strftime("%Y-%m-%d %H:%M") + ", one run each, tokens per second", "", "| | " + " | ".join(R) + " |", "|---|" + "---|" * len(R)]

    def line(name, f):
        L.append(f"| {name} | " + " | ".join(str(f(r)) for r in R.values()) + " |")
    line("1 chat writes", lambda r: r["one"]["per_chat_tps"])
    line("3 chats, each", lambda r: r["three"]["per_chat_tps"])
    line("**3 chats, together**", lambda r: r["three"]["total_tps"])
    line("Reads a long text", lambda r: f"{r['long']['prompt_tps']:,.0f}")
    line("Writes after the long text", lambda r: r["long"]["per_chat_gen_tps"])
    line("Card, MiB", lambda r: tg.show(r["three"]["card_mib"]))
    line("Weights in the DDR5, MiB", lambda r: f"{r['places']['ram_mib']:,}" if r["places"] else "?")
    if len(R) == 2:
        a, b = R.values()
        for name, x, y in (("one chat", a["one"]["per_chat_tps"], b["one"]["per_chat_tps"]), ("three chats together", a["three"]["total_tps"], b["three"]["total_tps"])):
            L += ["", f"With the helper {name}: {100 * (y / x - 1):+.0f}%. Differences under 15% can be chance." if x else ""]
    return "\n".join(L) + "\n"


def main():
    if not there(FILE, 34):
        raise SystemExit(f"The file is not there or not complete: {FILE}")
    if tg.healthy(tg.PORT):
        raise SystemExit("A model is already running on port 8081. Stop it first, or wait until its test is done.")
    used = tg.smi("memory.used")[0]
    if used is not None and used > 2500:
        raise SystemExit(f"{used:.0f} MiB of the card are already in use. Close the other model first (nvidia-smi shows it).")
    if tg.free_ram_gb() < NEED:
        raise SystemExit(f"Only {tg.free_ram_gb():.0f} GB of DDR5 are free, {NEED:.0f} are needed. Close the browser and other programs.")
    from llm import load_config
    key = load_config()["_key"]
    os.makedirs(tg.RUNS, exist_ok=True)
    R, out = {}, os.path.join(tg.AGENTS, "results", "bench")
    try:
        tg.say("== Nano alone")
        R["Without helper"] = measure(server(key, False, 700))
        if there(HELPER, 3.4):
            tg.say("\n== Nano with its draft helper")
            for room in (700, 4700):                                       # if llama.cpp forgets the helper when it divides the layers, the card is too full
                try:
                    R["With helper"] = measure(server(key, True, room))
                    break
                except RuntimeError as e:
                    tg.say(f"   That did not work{', once more with more free room on the card' if room == 700 else ''}. The end of the message:\n{str(e)[-1200:]}")
        else:
            tg.say(f"\nThe draft helper is not there or not complete, so it is left out: {HELPER}")
    except RuntimeError as e:
        tg.say(f"\n{e}")
    except KeyboardInterrupt:
        tg.say("\nStopped.")
    finally:
        for x in list(tg.RUNNING):
            tg.stop(x)
    if R:
        text = table(R)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "nano_speed.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        tg.say("\n" + text)


if __name__ == "__main__":
    main()
