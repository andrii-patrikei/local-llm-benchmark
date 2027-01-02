"""Second fractal test: does better maths beat a new card? Step skipping and double floats (two fp32 as one number), on every card and the processor.

Stop the model first, then:   python3 skip.py   (Windows: python skip.py)          The result is also written to skip_<computer>.md
"""
import array, ctypes as C, math, os, platform, random, shutil, subprocess, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from card import Card, Cuda
W, H = (int(x) for x in os.environ.get("SIZE", "1920x1080").split("x"))
N = int(os.environ.get("LIMIT", 50000))
SAMPLE = int(os.environ.get("SAMPLE", 1000))
CR, CI = "-0.743643887037158704752191506114774", "0.131825904205311970493132056385139"
WIDTHS = [1e-5, 1e-11, 1e-16, 1e-22, 1e-28]
BITS = 220
# name, kind of number, how careful a jump is (None: no jumps)
WAYS = [("fp64, as before", "fp64", None), ("double floats", "df64", None), ("fp32 with jumps", "fp32", 2.0 ** -24),
        ("double floats with jumps", "df64", 2.0 ** -46), ("fp64 with jumps", "fp64", 2.0 ** -53), ("fp64 with bold jumps", "fp64", 2.0 ** -40),
        ("double floats with bold jumps", "df64", 2.0 ** -40)]
os.makedirs("out", exist_ok=True)
REPORT = open(f"skip_{platform.node() or 'pc'}.md", "w", encoding="utf-8")

def say(text=""):
    print(text, flush=True); REPORT.write(text + "\n"); REPORT.flush()

def fixed(text):
    sign = -1 if text[0] == "-" else 1
    a, b = text.lstrip("-").split(".")
    return sign * ((int(a + b) << BITS) // 10 ** len(b))

def path(cr, ci, keep=False):
    x = y = 0
    four, out = 4 << (2 * BITS), array.array("d", [0.0, 0.0])
    for n in range(1, N + 1):
        x, y = ((x * x - y * y) >> BITS) + cr, ((2 * x * y) >> BITS) + ci
        if keep:
            out.extend((x / (1 << BITS), y / (1 << BITS)))
        if x * x + y * y > four:
            return n, out
    return N, out

def jumps(Z, eps, far):
    """Levels of (A, B, allowed distance). Level 0 is one step, every level joins two entries of the one below."""
    L = len(Z) // 2
    level = [(complex(2 * Z[2 * m], 2 * Z[2 * m + 1]), 1 + 0j, eps * abs(complex(2 * Z[2 * m], 2 * Z[2 * m + 1]))) for m in range(1, L - 1)]
    out = [level]
    while len(out[-1]) > 1:
        p, q = out[-1], []
        for i in range(0, len(p) - 1, 2):
            (a, b, r), (A, B, R) = p[i], p[i + 1]
            x = a * A
            big = abs(x) > 1e30 or abs(A * b + B) > 1e30           # would not fit into a float
            q.append((0j, 0j, 0.0) if big or not r or not R else (x, A * b + B, max(0.0, min(r, (R - abs(b) * far) / abs(a) if a else 0.0))))
        out.append(q)
    return out

def halves(x):
    h = C.c_float(x).value
    return h, C.c_float(x - h).value

def pack(levels, kind, s):
    start, a = array.array("i", [0]), array.array("d" if kind == "fp64" else "f")
    for l in levels:
        for A, B, r in l:
            v = (A.real, A.imag, B.real, B.imag)
            q = min((r / s) ** 2, 1e38)
            if kind == "df64":
                for x in v:
                    a.extend(halves(x))
                a.extend((q, 0.0))
            else:
                a.extend((*v, q, 0.0))
        start.append(start[-1] + len(l))
    return a, start

def processor():
    gxx = shutil.which("g++") or shutil.which(os.path.expanduser("~/.cuda12/bin/x86_64-conda-linux-gnu-g++"))
    if os.name == "nt" or not gxx or os.environ.get("NO_CPU"):
        say("Processor part: left out")
        return 0
    lib = os.path.join(os.path.dirname(os.path.dirname(gxx)), "lib")
    if subprocess.run([gxx, "-O3", "-march=native", "-fopenmp", "cpu_skip.cpp", "-o", "cpu_skip", "-Wl,-rpath," + lib]).returncode:
        sys.exit("g++ could not build cpu_skip.cpp. Send me this output, please.")
    return os.cpu_count()

say(f"# Step skipping and double floats, {platform.node()}, {time.strftime('%Y-%m-%d %H:%M')}\n")
cuda = Cuda()
pick = [int(x) for x in os.environ["CARDS"].split(",")] if os.environ.get("CARDS") else range(cuda.count)
for i in pick:
    card = Card(cuda, i); card.close()
    say(f"Card {i}: {card.name}, {card.used} of {card.total} MiB in use")
    if card.used > 3000:
        sys.exit("A model is probably running on this card. Stop it first, then start this again.")
threads = processor()
say(f"Picture: {W} x {H}, at most {N} steps per point, {SAMPLE} points checked exactly\n")
cr, ci = fixed(CR), fixed(CI)
t = time.perf_counter(); _, Z = path(cr, ci, True); say(f"Reference path: {1000 * (time.perf_counter() - t):.0f} ms in slow Python, once per place\n")
L = len(Z) // 2
I, F = C.c_int, C.c_double
for width in WIDTHS:
    step = width / W
    s = 2.0 ** round(math.log2(step))
    far = 0.5 * math.hypot(W * step, H * step)
    num, den = step.as_integer_ratio(); fs = (num << BITS) // den
    rng = random.Random(1); S = [(rng.randrange(W), rng.randrange(H)) for _ in range(SAMPLE)]
    good = [path(cr + (2 * x - 2 * (W // 2) + 1) * fs // 2, ci + (2 * y - 2 * (H // 2) + 1) * fs // 2)[0] for x, y in S]
    t = time.perf_counter(); made = {e: jumps(Z, e, far) for e in {w[2] for w in WAYS if w[2]}}; table = (time.perf_counter() - t) / len(made)
    say(f"## Picture {width:g} wide, {sum(good) / SAMPLE:.0f} steps per point on average\n")
    say("| Who | How | Seconds | Rounds per point | Wrong points | Biggest mistake |\n|---|---|---|---|---|---|")
    def line(who, how, sec, a, rounds):
        off = sorted(abs(a[y * W + x] - g) for (x, y), g in zip(S, good))
        say(f"| {who} | {how} | {sec:.4f} | {rounds} | {100 * sum(v > 0 for v in off) / SAMPLE:.1f} % | {off[-1]} steps |")
    for i in pick:
        card = Card(cuda, i); card.start(); o = card.memory(4 * W * H); h = array.array("i", bytes(4 * W * H))
        for how, kind, eps in WAYS:
            if kind == "df64":
                z = array.array("f", [v for x in Z for v in halves(x)])
            else:
                z = array.array("d" if kind == "fp64" else "f", Z)
            a, start = pack(made[eps], kind, s) if eps else (array.array("f", [0.0] * 8), array.array("i", [0]))
            p = [card.memory(len(q) * q.itemsize) for q in (z, a, start)]
            for q, b in zip(p, (z, a, start)):
                card.put(q, b)
            before = [o, p[0], I(L), p[1], p[2], I(len(start) - 1 if eps else 0)]
            card.picture("skip_" + kind, W, H, before, [I(N), F(step), F(s), I(1)], 1); card.get(h, o); rounds = sum(h) / W / H
            sec = card.picture("skip_" + kind, W, H, before, [I(N), F(step), F(s), I(0)]); card.get(h, o)
            line(f"card {i}", how, sec, h, f"{rounds:.0f}")
            for q in p:
                cuda("cuMemFree_v2", q)
        card.close()
    if threads:
        for how, _, eps in [w for w in WAYS if w[1] == "fp64" and w[2]]:
            a, start = pack(made[eps], "fp64", s)
            for name, b in (("orbit.bin", Z), ("jumps.bin", a), ("starts.bin", start)):
                with open("out/" + name, "wb") as f:
                    b.tofile(f)
            r = subprocess.run(["./cpu_skip", "out/orbit.bin", "out/jumps.bin", "out/starts.bin", *map(str, (W, H, N)), repr(step), repr(s), str(len(start) - 1), "out/skip", str(threads)],
                               stdout=subprocess.PIPE, text=True)
            if r.returncode:
                sys.exit("The processor program stopped. Send me everything you see here, please.")
            h = array.array("i")
            with open("out/skip", "rb") as f:
                h.frombytes(f.read())
            line("processor", how, float(r.stdout), h, "same")
    say(f"\nTable of jumps: {1000 * table:.0f} ms in slow Python, once per picture\n")
say(f"Ready. Send me {REPORT.name}")
