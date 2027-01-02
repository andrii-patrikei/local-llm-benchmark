"""Fractal speed test: fp32 and fp64, with and without perturbation, on every NVIDIA card of this computer and on the processor.

Stop the model first, then:   python3 speed.py   (Windows: python speed.py)
The result is also written to result_<computer>.md. No installation: needs only Python and the NVIDIA driver.
The processor part needs Linux, g++ and AVX-512, else it is left out. CARDS=0,1 picks cards, SIZE=1280x720 the picture.
"""
import array, os, platform, random, shutil, subprocess, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from card import Card, Cuda
W, H = (int(x) for x in os.environ.get("SIZE", "1920x1080").split("x"))
N = int(os.environ.get("LIMIT", 50000))
CR, CI = "-0.743643887037158704752191506114774", "0.131825904205311970493132056385139"
WIDTHS = [3.0, 1e-5, 1e-11, 1e-16, 1e-22, 1e-28]
BITS = 220
KINDS = ["direct_fp32", "direct_fp64", "perturb_fp32", "perturb_fp64"]
os.makedirs("out", exist_ok=True)
REPORT = open(f"result_{platform.node() or 'pc'}.md", "w", encoding="utf-8")

def say(text=""):
    print(text, flush=True); REPORT.write(text + "\n"); REPORT.flush()

def fixed(text):
    sign = -1 if text[0] == "-" else 1
    a, b = text.lstrip("-").split(".")
    return sign * ((int(a + b) << BITS) // 10 ** len(b))

def fixed_double(x):
    a, b = x.as_integer_ratio()
    return (a << BITS) // b

def path(cr, ci, keep=False):
    """Whole numbers with 220 bits, about 66 digits. Gives the step at which the point escapes."""
    x = y = 0
    four = 4 << (2 * BITS)
    out = array.array("d", [0.0, 0.0])
    for n in range(1, N + 1):
        x, y = ((x * x - y * y) >> BITS) + cr, ((2 * x * y) >> BITS) + ci
        if keep:
            out.extend((x / (1 << BITS), y / (1 << BITS)))
        if x * x + y * y > four:
            return n, out
    return N, out

def processor():
    """Threads of this computer if the processor part can run, else 0."""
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
    if subprocess.run([gxx, "-O3", "-march=native", "-fopenmp", "cpu.cpp", "-o", "cpu", "-Wl,-rpath," + lib]).returncode:
        sys.exit("g++ could not build cpu.cpp. Send me this output, please.")
    return os.cpu_count()

def run_cpu(args, threads):
    r = subprocess.run(["./cpu", *map(str, args), str(threads)], stdout=subprocess.PIPE, text=True)
    if r.returncode:
        sys.exit("The processor program stopped. Send me everything you see here, please.")
    return {a[4:]: (float(b), int(c)) for a, b, c in (line.split() for line in r.stdout.splitlines())}

def read(name):
    a = array.array("i")
    with open("out/cpu_" + name, "rb") as f:
        a.frombytes(f.read())
    return a

def busy(a, w, h):
    """Share of useful work when w x h neighbours have to wait for the slowest one (looks at every 4th row of groups)."""
    have = need = 0
    for y in range(0, H - h + 1, h * 4):
        for x in range(0, W - w + 1, w):
            g = [v for j in range(h) for v in a[(y + j) * W + x:(y + j) * W + x + w]]
            have += sum(g); need += max(g) * len(g)
    return 100 * have / need

say(f"# Fractal speed test, {platform.node()}, {time.strftime('%Y-%m-%d %H:%M')}\n")
cuda = Cuda()
pick = [int(x) for x in os.environ["CARDS"].split(",")] if os.environ.get("CARDS") else range(cuda.count)
if not cuda.count:
    sys.exit("The driver sees no card.")
names = {}
for i in pick:
    card = Card(cuda, i); names[i] = card.name; card.close()
    say(f"Card {i}: {card.name}, {card.total} MiB, {card.used} MiB in use")
    if card.used > 3000:
        sys.exit("A model is probably running on this card. Stop it first, then start this again.")
threads = processor()
say(f"Picture: {W} x {H}, at most {N} steps per point\n")
cr, ci = fixed(CR), fixed(CI)
for width in WIDTHS:
    step, parts = width / W, width in (1e-11, 1e-28)
    t = time.perf_counter(); length, Z = path(cr, ci, True); ref = time.perf_counter() - t
    if width == WIDTHS[0]:
        say(f"Reference path: {length} steps, {1000 * ref:.0f} ms in slow Python, once per place\n")
    who, last = [], {}
    for i in pick:
        card = Card(cuda, i); card.start()
        r, counts = card.test(Z, W, H, N, step, float(CR), float(CI), parts); card.close()
        who.append((f"card {i}", r, counts)); last[i] = r
    if threads:
        with open("out/orbit.bin", "wb") as f:
            Z.tofile(f)
        args = ["out/orbit.bin", W, H, N, repr(step), CR, CI, "out/"]
        r = run_cpu(args, threads); who.append(("processor", r, {k: read(k) for k in KINDS}))
    rng = random.Random(1); s = fixed_double(step)
    S = [(rng.randrange(W), rng.randrange(H)) for _ in range(300)]
    good = [path(cr + (2 * x - 2 * (W // 2) + 1) * s // 2, ci + (2 * y - 2 * (H // 2) + 1) * s // 2)[0] for x, y in S]
    best = who[0][2]["perturb_fp64"]
    say(f"## Picture {width:g} wide, {sum(best) / W / H:.0f} steps per point on average\n")
    say("| Who | How | Seconds | Billion steps per second | Wrong points |\n|---|---|---|---|---|")
    for name, r, counts in who:
        for k in KINDS:
            wrong = 100 * sum(counts[k][y * W + x] != g for (x, y), g in zip(S, good)) / len(S)
            say(f"| {name} | {k.replace('_', ' ')} | {r[k][0]:.4f} | {r[k][1] / r[k][0] / 1e9:.1f} | {wrong:.1f} % |")
    say()
    if parts:
        say("Where the time goes, perturbation:\n")
        for i in pick:
            r, c = last[i], {}
            for t in ("fp32", "fp64"):
                full, nomem = r["perturb_" + t][0], r["nomem_" + t][0]
                even = r["even_" + t][0] * r["perturb_" + t][1] / r["even_" + t][1]
                c[t] = [full, even, nomem - even, full - nomem, r["copy_" + t][0]]
            say(f"| Card {i}, {names[i]} | fp32 | fp64 |\n|---|---|---|")
            for j, what in enumerate(["Whole picture", "pure arithmetic", "waiting for the slowest neighbour", "reading the reference path and the rest", "extra: copy to normal memory"]):
                say(f"| {what} | " + " | ".join(f"{1000 * c[t][j]:.1f} ms ({100 * c[t][j] / c[t][0]:.0f} %)" for t in c) + " |")
            say(f"\nfp64 takes {c['fp64'][0] / c['fp32'][0]:.1f} times as long as fp32 on this card\n")
        say(f"Useful work in groups: 32 points of a card {busy(best, 8, 4):.0f} %, 16 floats {busy(best, 16, 1):.0f} %, 8 doubles of the processor {busy(best, 8, 1):.0f} %\n")

if threads:
    cores = len({tuple(l.split(",")) for l in subprocess.run(["lscpu", "-p=Core,Socket"], stdout=subprocess.PIPE, text=True).stdout.splitlines() if l[:1] != "#"})
    args[1:3], args[4] = [W // 4, H // 4], repr(4 * step)              # a small picture, one thread is slow
    every = run_cpu(args, threads); one = run_cpu(args, 1); real = run_cpu(args, cores)
    say(f"| Processor, perturbation | 1 thread | {cores} threads | {threads} threads |\n|---|---|---|---|")
    for t in ("fp32", "fp64"):
        k = "perturb_" + t; a = one[k][0]
        say(f"| {t} | {a:.3f} s | {real[k][0]:.3f} s ({a / real[k][0]:.1f}x) | {every[k][0]:.3f} s ({a / every[k][0]:.1f}x) |")
say(f"\nReady. Send me {REPORT.name}")
