"""Is a Titan V worth 500 dollars for simulations? A million Lorenz runs, each with other settings (rho, sigma): is it chaotic or not?

Stop the model first, then:   python3 lorenz.py   (Windows: python lorenz.py)       Writes lorenz_<computer>.md and, with matplotlib, lorenz_<computer>.png
Rule, fixed before the first run. A Titan V is worth it for this kind of work only if BOTH are true:
  1. Double floats are not good enough: they call more points wrong (chaotic or not) than plain luck does, by over 0.5 points in 100.
  2. The calculated Titan V is at least 3 times faster than the fastest good way on this computer.
"""
import array, ctypes as C, decimal, os, platform, random, shutil, subprocess, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from card import Card, Cuda
W, H = (int(x) for x in os.environ.get("SIZE", "1024x1024").split("x"))
STEP = 2.0 ** -9
WARM, STEPS = int(os.environ.get("WARM", 10240)), int(os.environ.get("STEPS", 51200))        # 20 and 100 units of time
R0, R1, S0, S1 = 0.0, 250.0, 1.0, 50.0
DR, DS = (R1 - R0) / W, (S1 - S0) / H
CHUNK, SHORT, TITAN = 512, 2048, 9.0             # a Titan V has about 9 times the fp64 speed of a 4070 Ti SUPER (6.8 against 0.74)
os.makedirs("out", exist_ok=True)
NAME = f"lorenz_{platform.node() or 'pc'}"
REPORT = open(NAME + ".md", "w", encoding="utf-8")

def say(text=""):
    print(text, flush=True); REPORT.write(text + "\n"); REPORT.flush()

def exact(i):
    """x after SHORT steps of the same RK4, with 50 digits."""
    D = decimal.Decimal; decimal.getcontext().prec = 50
    s, r, b, h = D(S0 + (i // W) * DS), D(R0 + (i % W) * DR), D(8.0 / 3.0), D(STEP)
    f = lambda q: (s * (q[1] - q[0]), q[0] * (r - q[2]) - q[1], q[0] * q[1] - b * q[2])
    go = lambda q, d, t: tuple(a + t * e for a, e in zip(q, d))
    q = (D(1), D(1), D(1))
    for _ in range(SHORT):
        a = f(q); c = f(go(q, a, h / 2)); d = f(go(q, c, h / 2)); e = f(go(q, d, h))
        q = tuple(x + h * (A + 2 * B + 2 * G + E) / 6 for x, A, B, G, E in zip(q, a, c, d, e))
    return float(q[0])

def card_run(card, kind, warm, steps, nudge=0.0):
    f = C.c_void_p(); card.cu("cuModuleGetFunction", C.byref(f), card.mod, ("lorenz_" + kind).encode())
    n, size = W * H, 4 if kind == "fp32" else 8
    o = card.memory(7 * n * size); t, done = time.perf_counter(), 0
    while done < warm + steps:
        part = min(CHUNK, (warm if done < warm else warm + steps) - done)
        args = [o, C.c_int(W), C.c_int(H), *(C.c_double(x) for x in (R0, DR, S0, DS, STEP, nudge)), C.c_int(part), C.c_int(done >= warm), C.c_int(done == 0)]
        card.cu("cuLaunchKernel", f, (n + 255) // 256, 1, 1, 256, 1, 1, 0, None, (C.c_void_p * len(args))(*[C.cast(C.byref(a), C.c_void_p) for a in args]), None)
        card.cu("cuCtxSynchronize"); done += part
    t = time.perf_counter() - t
    a = array.array("d" if kind == "fp64" else "f", bytes(7 * n * size)); card.get(a, o); card.cu("cuMemFree_v2", o)
    if kind == "df64":
        a = array.array("d", (a[i] + a[i + 1] for i in range(0, len(a), 2)))
    return t, array.array("d", (v / (steps * STEP) for v in a[6 * n:])) if steps else None, a[:n]

def cpu_run(warm, steps, threads, nudge=0.0):
    r = subprocess.run(["./cpu_lorenz", *map(str, (W, H)), *(repr(x) for x in (R0, DR, S0, DS, STEP, nudge)), str(warm), str(steps), "out/lorenz", str(threads)], stdout=subprocess.PIPE, text=True)
    if r.returncode:
        sys.exit("The processor program stopped. Send me everything you see here, please.")
    a = array.array("d")
    with open("out/lorenz", "rb") as f:
        a.frombytes(f.read())
    return float(r.stdout), a[:W * H], a[W * H:]

def processor():
    gxx = shutil.which("g++") or shutil.which(os.path.expanduser("~/.cuda12/bin/x86_64-conda-linux-gnu-g++"))
    if os.name == "nt" or not gxx or os.environ.get("NO_CPU"):
        say("Processor part: left out")
        return 0
    lib = os.path.join(os.path.dirname(os.path.dirname(gxx)), "lib")
    if subprocess.run([gxx, "-O3", "-march=native", "-mprefer-vector-width=512", "-fopenmp", "-Wno-psabi", "cpu_lorenz.cpp", "-o", "cpu_lorenz", "-Wl,-rpath," + lib]).returncode:
        sys.exit("g++ could not build cpu_lorenz.cpp. Send me this output, please.")
    return os.cpu_count()

say(f"# Lorenz runs, {platform.node()}, {time.strftime('%Y-%m-%d %H:%M')}\n")
cuda = Cuda(); number = int(os.environ.get("CARD", 0)); card = Card(cuda, number)
say(f"Card: {card.name}, {card.used} of {card.total} MiB in use")
if card.used > 3000:
    sys.exit("A model is probably running on this card. Stop it first, then start this again.")
card.start(); threads = processor()
say(f"{W * H:,} runs, {WARM + STEPS:,} steps each, rho {R0:g} to {R1:g}, sigma {S0:g} to {S1:g}\n")

where = random.Random(1).sample(range(W * H), 12); good = [exact(i) for i in where]
def digits(x):
    return sorted(abs(x[i] - g) / (abs(g) or 1) for i, g in zip(where, good))[len(where) // 2]

KINDS = [("card, real fp64", "fp64"), ("card, double floats", "df64"), ("card, fp32", "fp32")]
res = {}
card_run(card, "fp32", 0, 512)                                         # wakes the card up
for how, kind in KINDS:
    short = digits(card_run(card, kind, SHORT, 0)[2]); sec, lam, _ = card_run(card, kind, WARM, STEPS); res[how] = sec, lam, short
if threads:
    short = digits(cpu_run(SHORT, 0, threads)[2]); sec, lam, _ = cpu_run(WARM, STEPS, threads); res["processor, real fp64"] = sec, lam, short
base = res["card, real fp64"][1]
luck = card_run(card, "fp64", WARM, STEPS, 1e-9)[1]                   # the same with a start that is 0.000000001 off
LIMIT = 0.05
def differ(a):
    return 100 * sum((p > LIMIT) != (q > LIMIT) for p, q in zip(a, base)) / len(base)
def typical(a):
    return sum(abs(p - q) for p, q in zip(a, base)) / len(base)
card.close()

fastest = min(v[0] for k, v in res.items() if k != "card, fp32")
say("| How | Seconds | Speed | Typical error after 4 units of time | Other verdict (chaotic or not) | Exponent differs by |\n|---|---|---|---|---|---|")
for how, (sec, lam, short) in sorted(res.items(), key=lambda x: x[1][0]):
    say(f"| {how} | {sec:.2f} | {100 * fastest / sec:.0f} % | {short:.0e} | {differ(lam):.2f} % | {typical(lam):.4f} |")
say(f"| (only luck: start 1e-9 off) | | | | {differ(luck):.2f} % | {typical(luck):.4f} |")
say(f"\n100 % is the fastest way without fp32. Chaotic means: exponent over {LIMIT}. Here {100 * sum(v > LIMIT for v in base) / len(base):.0f} % of the runs are chaotic.\n")
if "4070 Ti SUPER" in card.name:
    titan, gain = res["card, real fp64"][0] / TITAN, 0
    extra = differ(res["card, double floats"][1]) - differ(luck); need = extra > 0.5
    fine = min(v[0] for k, v in res.items() if k != "card, fp32" and not (need and k == "card, double floats")); gain = fine / titan
    say(f"Titan V, calculated and not measured: {titan:.2f} s with real fp64, {gain:.1f} times the fastest good way here\n")
    if threads:
        say(f"Against the processor: {res['processor, real fp64'][0] / titan:.1f} times faster. A job of 10 hours on the processor would take {10 * titan / res['processor, real fp64'][0]:.1f} hours on a Titan V "
            f"and {10 * res['card, double floats'][0] / res['processor, real fp64'][0]:.1f} hours on this card with double floats\n")
    say(f"Rule 1, double floats not good enough: {'yes' if need else 'no'} ({extra:+.2f} points against luck)")
    say(f"Rule 2, at least 3 times faster: {'yes' if gain >= 3 else 'no'} ({gain:.1f})")
    say(f"**Verdict: {'worth a look' if need and gain >= 3 else 'not worth it for this kind of work'}**\n")
with open("out/map.f64", "wb") as f:
    base.tofile(f)
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, numpy as np
    fig = plt.figure(figsize=(15, 5), constrained_layout=True)
    x = np.array([1.0, 1, 1]); P = []
    f = lambda q: np.array([10 * (q[1] - q[0]), q[0] * (28 - q[2]) - q[1], q[0] * q[1] - 8 / 3 * q[2]])
    for i in range(20000):
        a = f(x); b = f(x + STEP / 2 * a); c = f(x + STEP / 2 * b); d = f(x + STEP * c); x = x + STEP / 6 * (a + 2 * b + 2 * c + d); P.append(x)
    P = np.array(P[500:]); ax = fig.add_subplot(131); ax.plot(P[:, 0], P[:, 2], lw=.4, color="#2a5d9f"); ax.set(xlabel="x", ylabel="z", title="One run: rho 28, sigma 10")
    ax = fig.add_subplot(132); m = ax.imshow(np.array(base).reshape(H, W), origin="lower", extent=(R0, R1, S0, S1), aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    ax.plot(28, 10, "k+", ms=10); ax.set(xlabel="rho", ylabel="sigma", title=f"{W * H:,} runs: red = chaotic"); fig.colorbar(m, label="largest Lyapunov exponent")
    bars = [(k, v[0], "#2a5d9f") for k, v in res.items() if k != "card, fp32"] + ([("Titan V (calculated)", titan, "#bbbbbb")] if "4070 Ti SUPER" in card.name else [])
    bars.sort(key=lambda b: -b[1]); ax = fig.add_subplot(133); q = ax.barh([b[0] for b in bars], [b[1] for b in bars], color=[b[2] for b in bars]); ax.bar_label(q, fmt="%.1f s", padding=3)
    ax.margins(x=.15); ax.set(xlabel="seconds, shorter is better", title="Time for the whole map"); ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(NAME + ".png", dpi=130); say(f"Picture: {NAME}.png")
except ImportError:
    say("No picture, because matplotlib is missing. The numbers are complete.")
say(f"Ready. Send me {REPORT.name} and the picture")
