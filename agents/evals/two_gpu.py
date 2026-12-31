"""Would a second graphics card help? Tested with the parts that are already in the PC.

The processor and its DDR5 memory play the second card:

  muse     Muse alone on the card, 1 and 3 chats. The number everything else is compared with
  fractal  the same, while the processor draws a deep zoom. Stands for: Muse on one card, fractals on the other
  second   a second Muse on the processor at the same time. Stands for: one Muse on each card
  split    one Muse, more and more of its layers in the DDR5 memory. Stands for: one Muse on two cards
  big      a bigger file (Q4) that is shared between card and DDR5 memory, if it was downloaded
  chats    4, 5 and 6 chats on the card you have
  power    1 and 3 chats with less and less power (asks for the sudo password, not part of the normal run)

DDR5 is much slower than any graphics card. So the speeds of "second" and "split" are NOT the speeds of two cards. What the test
shows: do the parts disturb each other, and do the times of the two halves simply add up? If they do, the time on a real second
card can be calculated, and the report does that.

  python evals/two_gpu.py --check           # no model, about a minute: is everything there, is the fractal right?
  python evals/two_gpu.py                   # everything except power
  python evals/two_gpu.py split big         # only these

two_gpu.sh does the same and also keeps the PC awake. Results: results/bench/two_gpu_<time>.md and .json, saved after every step.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
sys.path[:0] = [AGENTS, HERE]
import bench_server as bench  # noqa: E402
import machine  # noqa: E402

HOME = os.path.expanduser("~")
LLAMA = os.environ.get("LLAMA", f"{HOME}/.unsloth/llama.cpp")
MODELS = os.environ.get("GLIMMER_DIR", f"{HOME}/LLMs/models/glimmer")
BIG = os.environ.get("BIG", f"{HOME}/LLMs/models/glimmer_big/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
CUDA_LIBS = f"{HOME}/.unsloth/studio/unsloth_studio/lib/python3.13/site-packages/nvidia/cu13/lib"
RUNS = os.path.join(AGENTS, "runs", "two_gpu")
STEPS = ["muse", "fractal", "second", "split", "big", "chats", "power"]
PORT, PORT2 = 8081, 8082
NEED_GB = float(os.environ.get("NEED_GB", 16))                            # free memory for the Muse on the processor
MY_GBS = 672                                                              # memory speed of the 4070 Ti SUPER
OTHER = {"RTX 5060 Ti 16 GB": 448, "a second 4070 Ti SUPER": 672, "RTX 5070 Ti": 896}     # GB/s, from the data sheets
RUNNING = []                                                              # every program started here, so that all of them are stopped

ZOOM = r"""
// Deep zoom into the Mandelbrot set, the same picture again and again. One exact orbit comes from the file (made with whole numbers
// of 320 bits), every point only follows its small distance from it in double precision.
// zoom <orbit> <columns> <rows> <width> <steps> <threads> <seconds, 0 = one picture> <counts file or ->
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
int main(int argc, char** argv) {
    if (argc < 9) return 2;
    const int W = atoi(argv[2]), H = atoi(argv[3]), N = atoi(argv[5]), T = atoi(argv[6]);
    const double s = atof(argv[4]) / W, seconds = atof(argv[7]);
    std::vector<double> orbit(2 * (size_t)(N + 1));
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(orbit.data(), 16, N + 1, f) != (size_t)(N + 1)) { fprintf(stderr, "cannot read the orbit\n"); return 1; }
    fclose(f);
    const double* O = orbit.data();
    std::vector<uint16_t> out((size_t)W * H);
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    auto since = [](clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); };
    do {
        const auto t1 = clk::now();
        std::atomic<int> row{0};
        std::atomic<long long> total{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < T; t++) pool.emplace_back([&] {
            long long done = 0;
            for (int i; (i = row++) < H;) for (int j = 0; j < W; j++) {
                const double cx = (j - W / 2) * s, cy = (H / 2 - i) * s;
                double u = 0, v = 0;
                int m = 0, n = 1, count = 0;
                for (; n <= N; n++) {
                    const double p = O[2 * m], q = O[2 * m + 1];
                    const double a = 2 * (p * u - q * v) + u * u - v * v + cx, b = 2 * (p * v + q * u) + 2 * u * v + cy;
                    u = a; v = b; m++;
                    const double x = O[2 * m] + u, y = O[2 * m + 1] + v, far = x * x + y * y;
                    if (far > 4) { count = n; break; }
                    if (far < u * u + v * v) { u = x; v = y; m = 0; }      // closer to 0 than to the orbit: start again at its beginning
                }
                out[(size_t)i * W + j] = (uint16_t)count;
                done += count ? count : N;
            }
            total += done;
        });
        for (auto& t : pool) t.join();
        const double dt = since(t1);
        printf("%.4f %lld\n", dt, (long long)total);
        fflush(stdout);
    } while (since(t0) < seconds);
    if (strcmp(argv[8], "-")) { f = fopen(argv[8], "wb"); fwrite(out.data(), 2, out.size(), f); fclose(f); }
}
"""


# ---------------------------------------------------------------- the fractal

def orbit_file(steps=5000):
    """The orbit of the middle of the picture, exact to about 96 digits, as doubles."""
    path = os.path.join(RUNS, "orbit.bin")
    with open(os.path.join(HERE, "hard_tasks", "input", "centre.txt"), encoding="utf-8") as f:
        text = f.read().split()
    bits = 320
    x, y = (int(Fraction(text[i]) * 2 ** bits) for i in (1, 3))
    a = b = 0
    points = [(0.0, 0.0)]
    for _ in range(steps):
        a, b = (a * a - b * b >> bits) + x, (2 * a * b >> bits) + y
        points.append((a / (1 << bits), b / (1 << bits)))
    np.array(points).tofile(path)
    return path


def build_zoom():
    src, exe = os.path.join(RUNS, "zoom.cpp"), os.path.join(RUNS, "zoom")
    with open(src, "w", encoding="utf-8") as f:
        f.write(ZOOM)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-pthread", src, "-o", exe], check=True)
    return exe


def zoom_command(cols, rows, seconds, out="-", threads=None):
    return [os.path.join(RUNS, "zoom"), os.path.join(RUNS, "orbit.bin"), str(cols), str(rows), "7.2e-50", "5000",
            str(threads or machine.cores()), str(seconds), out]


def check_zoom():
    """The picture of the hard exam, compared with the right answer from there. Returns the number of wrong points."""
    out = os.path.join(RUNS, "check.bin")
    subprocess.run(zoom_command(240, 160, 0, out), check=True, stdout=subprocess.DEVNULL)
    mine = np.fromfile(out, np.uint16).reshape(160, 240)
    with np.load(os.path.join(HERE, "hard_tasks", "answers.npz")) as right:
        return int((mine != right["counts"]).sum())


def picture(path):
    """The same place in 1920 x 1280, for the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = os.path.join(RUNS, "picture.bin")
    subprocess.run(zoom_command(1920, 1280, 0, out), check=True, stdout=subprocess.DEVNULL)
    counts = np.fromfile(out, np.uint16).reshape(1280, 1920).astype(float)
    shown = np.ma.masked_array(np.log(np.maximum(counts, 1)), counts == 0)
    colours = plt.get_cmap("twilight_shifted").copy()
    colours.set_bad("black")
    low, high = np.percentile(shown.compressed(), [0.5, 99.5])
    plt.imsave(path, shown, cmap=colours, vmin=low, vmax=high)


class Fractal:
    """Draws in the background at low priority until the block ends. .seconds is the median time of one picture."""

    def __enter__(self):
        self.p = start(["nice", "-n", "10", *zoom_command(960, 640, 1e9)], stdout=subprocess.PIPE, text=True)
        self.rows, self.seconds = [], None
        self.t = threading.Thread(target=lambda: self.rows.extend((time.time(), float(x.split()[0])) for x in self.p.stdout), daemon=True)
        self.t.start()
        end = time.time() + 120
        while not self.rows and time.time() < end and self.p.poll() is None:
            time.sleep(0.1)
        if not self.rows:
            raise RuntimeError("The fractal program does not work.")
        self.since = time.time()
        return self

    def __exit__(self, *_):
        whole = [s for when, s in self.rows if when - s >= self.since] or [s for _, s in self.rows]     # only pictures from this time
        self.pictures, self.seconds = len(whole), round(statistics.median(whole), 3)
        stop(self.p)


# ---------------------------------------------------------------- the model servers

def start(cmd, **kw):
    p = subprocess.Popen(cmd, start_new_session=True, **kw)
    RUNNING.append(p)
    return p


def stop(p):
    """Ends a program and everything it has started, and waits until it is gone."""
    for sig, seconds in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        if p.poll() is not None:
            break
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            pass
        try:
            p.wait(seconds)
        except subprocess.TimeoutExpired:
            pass
    if p in RUNNING:
        RUNNING.remove(p)


def files():
    """(model, draft model or None)"""
    found = [(sorted(glob.glob(os.path.join(MODELS, x))) or [None])[0] for x in ("Muse*IQ3_XXS.gguf", "dflash-*.gguf")]
    return found[0], found[1]


def layers_of(path):
    """How many layers the model has, from the head of the GGUF file."""
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        def number(code):
            return struct.unpack("<" + code, f.read(struct.calcsize(code)))[0]

        def skip(kind):
            if kind == 8:
                f.seek(number("Q"), 1)
            elif kind == 9:
                inner, n = number("I"), number("Q")
                if inner in size:
                    f.seek(size[inner] * n, 1)
                else:
                    for _ in range(n):
                        skip(inner)
            else:
                f.seek(size[kind], 1)

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        number("I"), number("Q")
        for _ in range(number("Q")):
            name = f.read(number("Q")).decode("utf-8", "replace")
            kind = number("I")
            if name.endswith(".block_count") and kind in (4, 5, 10, 11):
                return number({4: "I", 5: "i", 10: "Q", 11: "q"}[kind])
            skip(kind)
    raise ValueError(f"No block_count in {path}")


class Server:
    """llama-server with the same settings as servers/pc/start_glimmer.sh. on_card: layers on the card, None = llama.cpp decides."""

    def __init__(self, key, name, model, draft=None, on_card=99, slots=1, ctx=65536, port=PORT, processor=False):
        self.key, self.name, self.port, self.log = key, name, port, os.path.join(RUNS, f"server_{name}.log")
        self.cmd = [os.path.join(LLAMA, "llama-server"), "-m", model, "--host", "127.0.0.1", "--port", str(port), "--alias", "glimmer", "--api-key", key,
                    "--parallel", str(slots), "--kv-unified", "-c", str(ctx), "--flash-attn", "on", "--no-context-shift",
                    "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--jinja", "--reasoning-effort", "medium",
                    "--temp", "1.0", "--top-p", "0.95", "--top-k", "64", "-t", str(machine.cores())]
        if on_card is not None:
            self.cmd += ["-ngl", str(on_card)]
        if draft:
            self.cmd += ["--model-draft", draft, "-ngld", "99", "--spec-type", "draft-dflash", "--spec-draft-n-max", "15"]
        self.env = {**os.environ, "LD_LIBRARY_PATH": f"{CUDA_LIBS}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
        if processor:
            self.env["CUDA_VISIBLE_DEVICES"] = "-1"                       # this one must not see the card

    def __enter__(self):
        say(f"   loading {self.name} ...")
        with open(self.log, "w", encoding="utf-8") as f:
            self.p = start(self.cmd, stdout=f, stderr=subprocess.STDOUT, env=self.env)
        end = time.time() + 600
        while not healthy(self.port):
            if self.p.poll() is not None or time.time() > end:
                stop(self.p)
                raise RuntimeError(f"{self.name} did not start. The end of {self.log}:\n{tail(self.log)}")
            time.sleep(0.5)
        self.ask(1, 32)                                                   # the first answer is always slow
        return self

    def __exit__(self, *_):
        stop(self.p)

    def ask(self, chats, tokens, history=2000):
        r = bench.run_case(f"http://127.0.0.1:{self.port}/v1", self.key, "glimmer", chats, history, tokens)
        if r["failed"]:
            raise RuntimeError(f"{self.name}: {r['failed']} of {chats} chats failed: {r['errors']}\n{tail(self.log)}")
        return r

    def layers(self):
        """(on the card, all) from the log, or None if this llama.cpp does not write it."""
        with open(self.log, encoding="utf-8", errors="replace") as f:
            m = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", f.read())
        return max(((int(a), int(b)) for a, b in m), key=lambda x: x[1], default=None)


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status == 200
    except (OSError, urllib.error.URLError):
        return False


def tail(path, n=25):
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-n:])


# ---------------------------------------------------------------- watching the card

def smi(what):
    try:
        out = subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return [float(x) if re.fullmatch(r"\s*[\d.]+\s*", x) else None for x in out.strip().splitlines()[0].split(",")]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return [None] * len(what.split(","))


class Card:
    """Memory (highest), power (mean) and temperature (highest) of the card while the block runs. Also the processor's temperature."""

    def __enter__(self):
        self.rows, self.done = [], threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()
        return self

    def run(self):
        while not self.done.is_set():
            self.rows.append([*smi("memory.used,power.draw,temperature.gpu"), machine.temperature()])
            self.done.wait(1)

    def __exit__(self, *_):
        self.done.set()
        self.t.join()
        mib, watt, card, cpu = ([x for x in c if x is not None] for c in zip(*self.rows))
        self.values = {"card_mib": max(mib, default=None), "card_watt": round(statistics.mean(watt)) if watt else None,
                       "card_temp": max(card, default=None), "cpu_temp": max(cpu, default=None)}


def measured(server, chats, tokens):
    with Card() as card:
        r = server.ask(chats, tokens)
    keep = {"chats": chats, "total_tps": r["total_gen_tps"], "per_chat_tps": r["per_chat_gen_tps"], "wall_s": r["wall_s"], **card.values}
    say(f"   {chats} chat{'s' * (chats > 1)}: {keep['per_chat_tps']} t/s each, {keep['total_tps']} t/s together, card {show(keep['card_mib'])} MiB, "
        f"{show(keep['card_watt'])} W, {show(keep['card_temp'])} °C")
    return keep


# ---------------------------------------------------------------- the steps

def step_muse(key, found, tokens):
    model, draft = files()
    with Server(key, "muse", model, draft, slots=3, ctx=196608) as s:
        return [measured(s, n, tokens) for n in (1, 3)]


def step_fractal(key, found, tokens):
    model, draft = files()
    say("   the fractal alone, 30 seconds")
    with Fractal() as alone:
        time.sleep(30)
    rows = []
    with Server(key, "muse", model, draft, slots=3, ctx=196608) as s:
        quiet = measured(s, 3, tokens)
        for n in (1, 3):
            with Fractal() as f:
                r = measured(s, n, tokens)
            rows.append({**r, "picture_s": f.seconds, "pictures": f.pictures})
            say(f"   one picture: {f.seconds} s ({alone.seconds} s without Muse)")
    return {"picture_alone_s": alone.seconds, "quiet": quiet, "together": rows}


def step_second(key, found, tokens):
    model, draft = files()
    few = max(24, tokens // 15)                                           # the processor writes slowly
    with Server(key, "second", model, slots=1, ctx=16384, port=PORT2, processor=True, on_card=0) as b:
        alone = measured(b, 1, few)
        with Server(key, "muse", model, draft, slots=3, ctx=196608) as a:
            quiet = measured(a, 3, tokens)
            slow, end = [], threading.Event()

            def keep_writing():
                while not end.is_set():
                    try:
                        slow.append(b.ask(1, few)["per_chat_gen_tps"])
                    except RuntimeError as e:
                        say(f"   {e}")
                        return
            t = threading.Thread(target=keep_writing)
            t.start()
            try:
                time.sleep(3)
                both = measured(a, 3, tokens)
            finally:
                end.set()
                t.join()
    return {"second_alone": alone, "card_alone": quiet, "card_together": both, "second_together_tps": round(statistics.median(slow), 1) if slow else None}


def step_split(key, found, tokens):
    """Without the draft model: with it the speed also depends on lucky guesses, and the times could not be added up."""
    model, _ = files()
    n = layers_of(model)
    rows = []
    for ram in (0, round(n * 0.15), round(n * 0.3), round(n * 0.5)):
        with Server(key, f"split_{ram}", model, on_card=n + 1 - ram) as s:           # + 1: the last step to a word counts as a layer
            say(f"   {n - ram} of {n} layers on the card, {ram} in the DDR5 memory")
            rows.append({"ram_layers": ram, "tokens": (few := tokens // 3 if ram == 0 else max(32, tokens // 8)), **measured(s, 1, few)})
    return {"layers": n, "rows": rows}


def step_big(key, found, tokens):
    if not os.path.exists(BIG):
        return {"missing": BIG}
    with Server(key, "big", BIG, on_card=None, ctx=65536) as s:
        r = measured(s, 1, max(64, tokens // 5))
        return {"file": os.path.basename(BIG), "gb": round(os.path.getsize(BIG) / 1e9, 1), "layers": layers_of(BIG), "on_card": s.layers(), **r}


def step_chats(key, found, tokens):
    model, draft = files()
    with Server(key, "chats", model, draft, slots=6, ctx=360448) as s:
        return [measured(s, n, tokens) for n in (3, 4, 5, 6)]


def step_power(key, found, tokens):
    model, draft = files()
    before, low, top = smi("power.limit,power.min_limit,power.max_limit")
    if None in (before, low, top):
        raise RuntimeError("nvidia-smi does not know the power limit of this card.")
    rows = []
    try:
        with Server(key, "power", model, draft, slots=3, ctx=196608) as s:
            for watt in [before, *(w for w in (250, 220, 200, 180) if low <= w < before)]:
                machine.as_root(["nvidia-smi", "-i", "0", "-pl", f"{watt:.0f}"])
                say(f"   limit {watt:.0f} W")
                rows += [{"limit": watt, **measured(s, n, tokens)} for n in (1, 3)]
    finally:
        machine.as_root(["nvidia-smi", "-i", "0", "-pl", f"{before:.0f}"])
        say(f"   the limit is {before:.0f} W again")
    return rows


# ---------------------------------------------------------------- the report

def show(x, digits=0):
    return "?" if x is None else f"{x:.{digits}f}"


def change(new, old):
    return "?" if not new or not old else f"{100 * (new / old - 1):+.0f}%"


def line_fit(rows):
    """(ms for a word with everything on the card, extra ms per layer in the DDR5 memory, how far the middle tests are off in %).
    The line goes through the first and the last test only. The ones between show if times really add up."""
    k, ms = [r["ram_layers"] for r in rows], [1000 / r["per_chat_tps"] for r in rows]
    extra = (ms[-1] - ms[0]) / (k[-1] - k[0])
    return ms[0], extra, [100 * ((ms[0] + extra * a) / b - 1) for a, b in zip(k[1:-1], ms[1:-1])]


def two_cards(ms, share, gbs):
    """Milliseconds for a word if `share` of the layers sits on a second card with this memory speed. 0.5 ms for the way between the cards."""
    return ms * ((1 - share) + share * MY_GBS / gbs) + 0.5


def report(res):
    L = [f"# Would a second graphics card help? {res['date'][:16].replace('T', ' ')}", "",
         "Tested with one card. The processor and its DDR5 memory play the second one ([two_gpu.py](../../evals/two_gpu.py)). "
         f"One run each, {res['tokens']} tokens per answer, clock limit {res['clock_limit_ghz']} GHz.", ""]
    head = "| Chats | Each | Together | Card memory | Power | Card |\n|---|---|---|---|---|---|"

    def row(r):
        return (f"| {r['chats']} | {r['per_chat_tps']} t/s | {r['total_tps']} t/s | {show(r['card_mib'])} MiB | {show(r['card_watt'])} W | "
                f"{show(r['card_temp'])} °C |")
    if r := res.get("muse"):
        L += ["## Muse alone", "", head, *map(row, r), ""]
    if r := res.get("fractal"):
        a = r["together"][-1]
        slow, pic = change(a["total_tps"], r["quiet"]["total_tps"]), change(a["picture_s"], r["picture_alone_s"])
        L += ["## Muse on the card, a deep zoom on the processor", "", "| | Alone | Together | Change |", "|---|---|---|---|",
              f"| Muse, 3 chats | {r['quiet']['total_tps']} t/s | {a['total_tps']} t/s | {slow} |",
              f"| One picture (960 x 640) | {r['picture_alone_s']} s | {a['picture_s']} s | {pic} |", "",
              f"The processor was at {show(a['cpu_temp'])} °C at most. With a real second card the fractal leaves the processor, so the two should disturb each other even less.", ""]
    if r := res.get("second"):
        L += ["## Two Muses at the same time, one on the card, one on the processor", "", "| | Alone | Together | Change |", "|---|---|---|---|",
              f"| Muse on the card, 3 chats | {r['card_alone']['total_tps']} t/s | {r['card_together']['total_tps']} t/s | "
              f"{change(r['card_together']['total_tps'], r['card_alone']['total_tps'])} |",
              f"| Muse on the processor, 1 chat | {r['second_alone']['per_chat_tps']} t/s | {show(r['second_together_tps'], 1)} t/s | "
              f"{change(r['second_together_tps'], r['second_alone']['per_chat_tps'])} |", "",
              "What counts is the first row: does the Muse on the card stay as fast? The second row is the speed of DDR5, not of a card.", ""]
    if r := res.get("split"):
        ms, extra, off = line_fit(r["rows"])
        worst, n = max(map(abs, off)), r["layers"]
        L += ["## One Muse in two memories", "", "Without the draft model, 1 chat.", "", "| Layers on the card | In DDR5 | Speed | Time for a word | Card memory |",
              "|---|---|---|---|---|", *(f"| {n - x['ram_layers']} | {x['ram_layers']} | {x['per_chat_tps']} t/s | {1000 / x['per_chat_tps']:.1f} ms | "
                                         f"{show(x['card_mib'])} MiB |" for x in r["rows"]), "",
              f"A layer takes {ms / n:.2f} ms on the card and {ms / n + extra:.2f} ms in the DDR5 memory, {(ms / n + extra) / (ms / n):.0f} times as long.", ""]
        if worst <= 10:
            L += [f"**The times add up:** the tests in the middle are at most {worst:.0f}% away from a straight line (the rule before the test was 10%). "
                  "So two real cards can be calculated. Half of the layers on the second card, no draft model:", "",
                  "| Second card | Calculated speed, 1 chat |", "|---|---|", f"| none, all on this card | {1000 / ms:.0f} t/s (measured) |",
                  *(f"| {c} | about {1000 / two_cards(ms, 0.5, g):.0f} t/s |" for c, g in OTHER.items()), "",
                  "So a split does not make this file faster. It makes room for a bigger one. This is a calculation from memory speeds, not a measurement.", ""]
        else:
            L += [f"**The times do not add up:** a test in the middle is {worst:.0f}% away from a straight line (the rule before the test was 10%). "
                  "So no speed for two real cards is calculated here.", ""]
        free = r["rows"][0]["card_mib"]
        if free:
            L += [f"With all layers on the card, 65,536 tokens and no draft model it needs {free:.0f} MiB. "
                  + ("That would fit on a 12 GB card (about 12,200 MiB)." if free <= 11900 else "That is too much for a 12 GB card (about 12,200 MiB, with some reserve)."), ""]
    if r := res.get("big"):
        L += ["## A bigger file, shared between card and DDR5", ""]
        if "missing" in r:
            L += [f"Left out, the file is not there: {r['missing']}", ""]
        else:
            on, everything = r["on_card"] or (None, r["layers"] + 1)
            L += [f"{r['file']} ({r['gb']} GB), 65,536 tokens, no draft model: **{r['per_chat_tps']} t/s**, card memory {show(r['card_mib'])} MiB, "
                  f"{show(on)} of {everything} layers on the card.", ""]
            if on is not None and on >= everything:
                L += ["**It fits completely on the card you have.** For this file no second card is needed.", ""]
            elif on is not None:
                L += [f"{everything - on} layers had to go into the DDR5 memory. On a second card they would be many times faster.", ""]
    if r := res.get("chats"):
        L += ["## More chats on this card", "", head, *map(row, r), ""]
        best = max(r, key=lambda x: x["total_tps"])
        L += [f"Most text per second: {best['chats']} chats, {change(best['total_tps'], r[0]['total_tps'])} compared with 3. Each chat then has {360448 // best['chats']:,} tokens.", ""]
    if r := res.get("power"):
        L += ["## Less power for the card", "", "| Limit | 1 chat | 3 chats together | Change | Real power | Card |", "|---|---|---|---|---|---|"]
        for one, three in zip(r[::2], r[1::2]):
            L += [f"| {one['limit']:.0f} W | {one['per_chat_tps']} t/s | {three['total_tps']} t/s | {change(three['total_tps'], r[1]['total_tps'])} | "
                  f"{show(three['card_watt'])} W | {show(three['card_temp'])} °C |"]
        L += [""]
    if res["errors"]:
        L += ["## Did not work", "", *(f"- {k}: {v.splitlines()[0]}" for k, v in res["errors"].items()), ""]
    return "\n".join(L)


# ---------------------------------------------------------------- the main program

def say(text):
    print(text, flush=True)


def free_ram_gb():
    m = re.search(r"MemAvailable:\s+(\d+)", machine.read("/proc/meminfo"))
    return int(m.group(1)) / 1e6 if m else 0


def problems():
    model, draft = files()
    bad = []
    if not os.path.exists(os.path.join(LLAMA, "llama-server")):
        bad.append(f"No llama-server in {LLAMA}")
    if not model:
        bad.append(f"No Muse file (Muse*IQ3_XXS.gguf) in {MODELS}")
    if not draft:
        bad.append(f"No draft model (dflash-*.gguf) in {MODELS}")
    if not shutil.which("nvidia-smi"):
        bad.append("nvidia-smi is missing")
    if free_ram_gb() < NEED_GB:
        bad.append(f"Only {free_ram_gb():.0f} GB of memory are free, {NEED_GB:.0f} are needed. Close the browser and other big programs")
    for port in (PORT, PORT2):
        if healthy(port):
            bad.append(f"A model is already running on port {port}. Stop it first: Ctrl+C in its window")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", help=f"{', '.join(STEPS)}. Nothing: all except power")
    ap.add_argument("--check", action="store_true", help="no model, only: is everything there?")
    ap.add_argument("--tokens", type=int, default=1500, help="tokens per answer on the card")
    ap.add_argument("--out", default=os.path.join(AGENTS, "results", "bench"))
    a = ap.parse_args()
    if wrong := [s for s in a.steps if s not in STEPS]:
        ap.error(f"unknown: {', '.join(wrong)}. Possible: {', '.join(STEPS)}")
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    say("Building the fractal and comparing it with the right picture ...")
    build_zoom()
    orbit_file()
    wrong = check_zoom()
    say(f"   {wrong} of 38,400 points are wrong" + (", fine" if wrong <= 38 else ""))
    bad = problems() + ([] if wrong <= 38 else ["The fractal is wrong, its times would mean nothing"])
    model, _ = files()
    if model:
        say(f"Muse: {os.path.basename(model)}, {layers_of(model)} layers. Processor: {machine.cores()} cores, limit {machine.limit_ghz()} GHz. Free memory: {free_ram_gb():.0f} GB")
    say(f"Bigger file: {BIG if os.path.exists(BIG) else 'not there, the step big will be left out'}")
    if bad:
        raise SystemExit("\nNot ready:\n- " + "\n- ".join(bad))
    if a.check:
        picture(os.path.join(RUNS, "deep_zoom.png"))
        return say(f"\nEverything is there. Look at the fractal: {os.path.join(RUNS, 'deep_zoom.png')}")

    from llm import load_config
    key = load_config()["_key"]
    when = dt.datetime.now()
    res = {"date": when.isoformat(timespec="seconds"), "tokens": a.tokens, "clock_limit_ghz": machine.limit_ghz(), "model": os.path.basename(model), "errors": {}}
    name = os.path.join(a.out, f"two_gpu_{when:%Y%m%d-%H%M%S}")
    try:
        for i, step in enumerate(chosen := a.steps or STEPS[:-1], 1):
            say(f"\n== {dt.datetime.now():%H:%M}  {step} ({i} of {len(chosen)})")
            try:
                res[step] = globals()[f"step_{step}"](key, res, a.tokens)
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as e:      # the other steps still make sense
                res["errors"][step] = str(e)
                say(f"   DID NOT WORK: {e}")
            for end, text in ((".json", json.dumps(res, indent=1) + "\n"), (".md", report(res))):
                with open(name + end, "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)
    except KeyboardInterrupt:
        say("\nStopped. The finished steps are saved.")
    finally:
        for p in list(RUNNING):
            stop(p)
    if os.path.exists(name + ".md"):
        say("\n" + report(res) + f"\nSaved: {name}.md")


if __name__ == "__main__":
    main()
