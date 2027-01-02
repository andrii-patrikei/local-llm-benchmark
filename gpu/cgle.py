"""Physics test: turbulent waves (complex Ginzburg-Landau equation), a whole field of connected points. Card against processor, fp32 to fp256.

Stop the model first, then:   python3 cgle.py   (Windows: python cgle.py)       Writes cgle_<computer>.md and, with matplotlib, cgle_<computer>.png
"fp256" here is four fp64 numbers used as one: 212 bits, about 63 digits (a real fp256 has 237 bits).

Rule, fixed before the first run. A Titan V pays off for such work if, calculated at its best, it is at least 3 times faster than the fastest good way here:
  a) for a big field (4096 x 4096) with fp64 or double floats        b) for fp256
"""
import array, ctypes as C, math, os, platform, random, shutil, subprocess, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from card import Card, Cuda
SMALL, BIG = int(os.environ.get("SMALL", 512)), int(os.environ.get("BIG", 4096))
WORK = float(os.environ.get("WORK", 1))                  # less than 1: a shorter test
END = int(os.environ.get("END", 300))                    # how long the number types are compared, in units of time
H = 2.0 ** -6
PARTS = {"fp32": ("f", 1), "fp64": ("d", 1), "df64": ("f", 2), "fp256": ("d", 4)}
CALC, BYTES, TITAN_CALC, TITAN_MEM = 31, 48, 6.8e12, 653e9        # per point and quarter step in fp64: sums, bytes. Titan V: sums and bytes per second
os.makedirs("out", exist_ok=True)
NAME = f"cgle_{platform.node() or 'pc'}"
REPORT = open(NAME + ".md", "w", encoding="utf-8")

def say(text=""):
    print(text, flush=True); REPORT.write(text + "\n"); REPORT.flush()

def start(n, seed=1):
    """Small random waves, numbers that even fp32 holds exactly. Fields over 1024 repeat a block, only for the speed."""
    b = min(n, 1024); rng = random.Random(seed); out = array.array("d")
    for _ in range(2):
        rows = [array.array("d", (rng.randrange(-2048, 2048) / 2 ** 14 for _ in range(b))) * (n // b) for _ in range(b)]
        for y in range(n):
            out.extend(rows[y % b])
    return out

class Field:
    """A field on the card."""
    def __init__(self, card, kind, n, u):
        self.card, self.kind, self.n, (self.code, self.parts) = card, kind, n, PARTS[kind]
        size = 4 if self.code == "f" else 8
        zero, N = bytes(size * (self.parts - 1) * n * n), n * n
        a = array.array(self.code, u[:N]); a.frombytes(zero); a.extend(array.array(self.code, u[N:])); a.frombytes(zero)
        self.box = [card.memory(len(a) * size) for _ in range(3)]; card.put(self.box[0], a); self.a = a
        self.f = C.c_void_p(); card.cu("cuModuleGetFunction", C.byref(self.f), card.mod, ("cgle_" + kind).encode())

    def run(self, steps):
        S, A, B = self.box; n, cu = self.n, self.card.cu; W = C.c_int(n); calls = []
        for S, B in ((S, B), (B, S)):
            for u, o, c, by3 in ((S, A, H / 4, 0), (A, B, H, 1), (B, A, H / 2, 0), (A, B, H, 0)):
                args = [S, u, o, W, W, C.c_double(c), C.c_int(by3)]
                calls.append((C.c_void_p * 7)(*[C.cast(C.byref(a), C.c_void_p) for a in args])); calls[-1].keep = args
        every = max(1, min(64, 2 ** 22 // (n * n)))
        t = time.perf_counter()
        for s in range(steps):
            for g in range(4):
                cu("cuLaunchKernel", self.f, (n + 31) // 32, (n + 7) // 8, 1, 32, 8, 1, 0, None, calls[4 * (s % 2) + g], None)
            if s % every == every - 1:
                cu("cuCtxSynchronize")
        cu("cuCtxSynchronize"); t = time.perf_counter() - t
        if steps % 2:
            self.box[0], self.box[2] = self.box[2], self.box[0]
        return t

    def top(self):
        """The field as fp64 (for fp256 only its biggest part)."""
        self.card.get(self.a, self.box[0]); N = self.n ** 2; M = self.parts * N; a = self.a
        re, im = a[:N], a[M:M + N]
        if self.kind == "df64":
            return array.array("d", map(float.__add__, re, a[N:2 * N])) + array.array("d", map(float.__add__, im, a[M + N:M + 2 * N]))
        return array.array("d", re) + array.array("d", im)

    def close(self):
        for p in self.box:
            self.card.cu("cuMemFree_v2", p)

def cpu(kind, n, u, steps, reps):
    N, zero = n * n, bytes(8 * 3 * n * n if kind == "fp256" else 0)
    with open("out/in", "wb") as f:
        u[:N].tofile(f); f.write(zero); u[N:].tofile(f); f.write(zero)
    # All threads wait for each other after every pass. One busy program in the background can then stop all of them, so several ways are tried.
    ways = [(threads, {})] if reps == 1 else [(threads, {}), (max(1, threads - 2), {}), (cores, {"OMP_PROC_BIND": "spread", "OMP_PLACES": "cores"}), (max(1, cores - 2), {})]
    best = None
    for count, env in ways:
        r = subprocess.run(["./cpu_" + kind, "out/in", "out/field", str(n), str(n), repr(H), str(steps), str(reps), str(count)], stdout=subprocess.PIPE, text=True, env=dict(os.environ, **env))
        if r.returncode:
            sys.exit("The processor program stopped. Send me everything you see here, please.")
        sec = float(r.stdout); tried.append((n, kind, count, 4 * steps * n * n / sec / 1e9)); best = min(best or sec, sec)
    a = array.array("d")
    with open("out/field", "rb") as f:
        a.frombytes(f.read())
    os.remove("out/in"); os.remove("out/field")
    return best, a[:N] + a[len(a) // 2:len(a) // 2 + N]

def processor():
    try:
        with open("/proc/cpuinfo") as f:
            good = " avx512f " in f.read().replace("\n", " ")
    except OSError:
        good = False
    gxx = shutil.which("g++") or shutil.which(os.path.expanduser("~/.cuda12/bin/x86_64-conda-linux-gnu-g++"))
    if not good or not gxx or os.environ.get("NO_CPU"):
        say("Processor part: left out (it needs Linux, g++ and AVX-512)")
        return 0
    lib = os.path.join(os.path.dirname(os.path.dirname(gxx)), "lib")
    for out, more in (("cpu_fp64", []), ("cpu_fp256", ["-DQUAD", "-ffp-contract=off"])):
        if subprocess.run([gxx, "-O3", "-march=native", "-fopenmp", "-Wno-psabi", *more, "cpu_cgle.cpp", "-o", out, "-Wl,-rpath," + lib]).returncode:
            sys.exit("g++ could not build cpu_cgle.cpp. Send me this output, please.")
    return os.cpu_count()

say(f"# Turbulent waves (complex Ginzburg-Landau), {platform.node()}, {time.strftime('%Y-%m-%d %H:%M')}\n")
cuda = Cuda(); card = Card(cuda, int(os.environ.get("CARD", 0)))
say(f"Card: {card.name}, {card.used} of {card.total} MiB in use")
if card.used > 3000:
    sys.exit("A model is probably running on this card. Stop it first, then start this again.")
card.start(); threads = processor(); tried = []
if threads:
    cores = len({l for l in subprocess.run(["lscpu", "-p=Core,Socket"], stdout=subprocess.PIPE, text=True).stdout.splitlines() if l[:1] != "#"})

# 1. speed: (title, side of the field, number type, steps)
JOBS = [(SMALL, "fp32", 4000), (SMALL, "df64", 2000), (SMALL, "fp64", 2000), (SMALL, "fp256", 60), (BIG, "fp32", 60), (BIG, "df64", 40), (BIG, "fp64", 40)]
u = {n: start(n) for n in (SMALL, BIG)}
speed = {}
for n, kind, steps in JOBS:
    steps = max(2, int(steps * WORK)); f = Field(card, kind, n, u[n]); f.run(2); t = sorted(f.run(steps) for _ in range(3))[1]; f.close()
    speed[n, kind, "card"] = 4 * steps * n * n / t / 1e9
    if threads and kind in ("fp64", "fp256"):
        speed[n, kind, "processor"] = 4 * steps * n * n / cpu(kind, n, u[n], steps, 3)[0] / 1e9
say(f"\n## Speed, billion points per second (one point = a quarter of a time step)\n")
say("| Field | Numbers | Card | Processor | Card against processor |\n|---|---|---|---|---|")
label = {"fp32": "fp32", "df64": "double floats", "fp64": "fp64", "fp256": "fp256 (four fp64)"}
for n, kind, _ in JOBS:
    a, b = speed[n, kind, "card"], speed.get((n, kind, "processor"))
    say(f"| {n} x {n} | {label[kind]} | {a:.3g} | {f'{b:.3g}' if b else ''} | {f'{a / b:.1f}x' if b else ''} |")
if threads:
    say("\nProcessor with different numbers of threads, the fastest one counts: " + "; ".join(f"{n} {label[k]}: " + ", ".join(f"{c} threads {v:.3g}" for m, q, c, v in tried if (m, q) == (n, k)) for n, k in dict.fromkeys((m, q) for m, q, _, _ in tried)))
a = speed[BIG, "fp64", "card"]
say(f"\nBig field with fp64: the card moves about {a * BYTES:.0f} GB per second and does {a * CALC:.0f} billion sums per second" +
    (f", the processor {speed[BIG, 'fp64', 'processor'] * BYTES:.0f} GB and {speed[BIG, 'fp64', 'processor'] * CALC:.0f} billion" if threads else "") + "\n")

# 2. how long is each number type right? The same start, compared with fp256
n, chunk = 128, int(5 / H); v = start(n, 2)
fields = {k: Field(card, k, n, v) for k in PARTS}; times, err = [], {k: [] for k in PARTS if k != "fp256"}
for t in range(5, END + 1, 5):
    for f in fields.values():
        f.run(chunk)
    true = fields["fp256"].top(); size = math.sqrt(sum(x * x for x in true)); times.append(t)
    for k in err:
        err[k].append(math.sqrt(sum((x - y) ** 2 for x, y in zip(fields[k].top(), true))) / size)
true = fields["fp256"].top()
say("## How long is each number type right? The same start, compared with fp256\n")
say("| Numbers | Error after 5 units of time | Right (error under 1 %) until |\n|---|---|---|")
for k in err:
    good = [t for t, e in zip(times, err[k]) if e < .01]; ok = len(good) == len(times)
    say(f"| {label[k]} | {err[k][0]:.0e} | {'the end, ' if ok else ''}{max(good) if good else 0} |")
if threads:
    other = cpu("fp256", n, v, len(times) * chunk, 1)[1]
    say(f"\nCheck: fp256 on the processor and on the card differ by {max(abs(x - y) for x, y in zip(other, true)):.0e} at the end")
for f in fields.values():
    f.close()
say()

# 3. the Titan V, calculated at its best: the slower one of sums and memory
if "4070 Ti SUPER" in card.name and threads:
    t64 = min(TITAN_CALC / CALC, TITAN_MEM / BYTES) / 1e9
    best = max(speed[BIG, "fp64", "card"], speed[BIG, "df64", "card"], speed[BIG, "fp64", "processor"])
    t256 = speed[SMALL, "fp256", "card"] * 9; best256 = max(speed[SMALL, "fp256", "card"], speed[SMALL, "fp256", "processor"])
    say("## Titan V, calculated and not measured\n")
    say("| Job | Best here | Titan V at its best | Gain |\n|---|---|---|---|")
    say(f"| Big field, fp64 quality | {best:.3g} | {t64:.3g} | {t64 / best:.1f}x |")
    say(f"| fp256 | {best256:.3g} | {t256:.3g} | {t256 / best256:.1f}x |")
    say(f"\nRule a, big fields: **{'pays off' if t64 / best >= 3 else 'does not pay off'}**. Rule b, fp256: **{'pays off' if t256 / best256 >= 3 else 'does not pay off'}**\n")

# 4. pictures
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, numpy as np
    n = 1024 if WORK >= 1 else 256; f = Field(card, "fp64", n, start(n, 3)); f.run(int(150 / H)); a = np.array(f.top()).reshape(2, n, n); f.close()
    fig = plt.figure(figsize=(17, 5.4), constrained_layout=True); g = fig.add_gridspec(1, 3, width_ratios=(1, 1.1, 1.2))
    ax = fig.add_subplot(g[0]); ax.imshow(np.hypot(*a), cmap="magma"); ax.set(title=f"Turbulent waves, {n} x {n} points", xticks=[], yticks=[])
    ax = fig.add_subplot(g[1]); col = {"fp32": "#d1793b", "df64": "#4b9b7a", "fp64": "#2a5d9f"}
    for k in err:
        ax.semilogy(times, np.maximum(err[k], 1e-18), color=col[k], label=label[k])
    ax.axhline(.01, color="#999999", lw=.8, ls="--"); ax.set(xlabel="time in the simulation", ylabel="error against fp256", title="How long is each number type right?"); ax.legend(frameon=False)
    rows = [(f"{label[k]}, {n}²", speed[n, k, "card"], speed.get((n, k, "processor"))) for n, k, _ in JOBS][::-1]; y = np.arange(len(rows)); ax = fig.add_subplot(g[2])
    q = ax.barh(y + .2, [r[1] for r in rows], .38, color="#2a5d9f", label="card"); ax.bar_label(q, fmt="%.3g", padding=3)
    k = [i for i, r in enumerate(rows) if r[2]]
    if k:
        q = ax.barh(y[k] - .2, [rows[i][2] for i in k], .38, color="#d1793b", label="processor"); ax.bar_label(q, fmt="%.3g", padding=3)
    ax.set_xscale("log"); ax.margins(x=.15); ax.set_yticks(y, [r[0] for r in rows]); ax.set(xlabel="billion points per second, longer is better", title="Speed"); fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="outside upper right", ncols=2)
    for ax in fig.axes[1:]:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(NAME + ".png", dpi=130); say(f"Picture: {NAME}.png")
except ImportError:
    say("No picture, because matplotlib is missing. The numbers are complete.")
card.close()
say(f"Ready. Send me {REPORT.name} and the picture")
