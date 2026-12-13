
import csv, math, os, time
import gmpy2
import mpmath

def run_float(N):
    x = float("0.1")
    for _ in range(N):
        x = 4 * x * (1 - x)
    return x

def run_gmpy2(N, bits):
    ctx = gmpy2.get_context()
    ctx.precision = bits
    ctx.round = gmpy2.RoundToNearest
    x = gmpy2.mpfr("0.1")
    for _ in range(N):
        x = 4 * x * (1 - x)
    return x

def run_mpmath(N, bits):
    mp = mpmath.mp
    mp.prec = bits
    x = mp.mpf("0.1")
    for _ in range(N):
        x = 4 * x * (1 - x)
    return x

CONFIGS = [
    ("Python-float",  53,  run_float),
    ("Python-gmpy2", 128,  lambda N: run_gmpy2(N, 128)),
    ("Python-gmpy2", 256,  lambda N: run_gmpy2(N, 256)),
    ("Python-mpmath", 128, lambda N: run_mpmath(N, 128)),
    ("Python-mpmath", 256, lambda N: run_mpmath(N, 256)),
]

TARGET = 2.0  # seconds per timed run (spec: 1-30 s)
rows = []
for lang, bits, fn in CONFIGS:
    # probe with N = 1e5 (spec: start there, then scale)
    t0 = time.perf_counter(); fn(100_000); probe = time.perf_counter() - t0
    per_step = probe / 100_000
    N = TARGET / per_step
    # round to 2 significant figures, clamp to [1e5, 1e9]
    N = int(round(N, -max(0, int(math.floor(math.log10(N))) - 1)))
    N = max(100_000, min(N, 1_000_000_000))
    # 3 timed repeats, report the best (min seconds)
    best = None
    for _ in range(3):
        t0 = time.perf_counter(); fn(N); dt = time.perf_counter() - t0
        if best is None or dt < best:
            best = dt
    ns = best / N * 1e9
    print(f"{lang:14s} bits={bits:4d}  probe={probe*1e3:8.2f} ms/1e5  N={N:>10,d}  best={best:6.3f} s  {ns:12.1f} ns/step")
    rows.append([lang, str(bits), str(N), "%.6f" % best, "%.1f" % ns])

# upsert (idempotent): drop previous Python-* rows, keep others
path, header = "speed.csv", ["language", "bits", "N", "seconds", "ns_per_step"]
existing = []
if os.path.exists(path):
    with open(path, newline="") as f:
        r = list(csv.reader(f))
    if r and r[0] == header:
        existing = [row for row in r[1:] if row and not row[0].startswith(("Python-float", "Python-gmpy2", "Python-mpmath"))]
with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(existing)
    w.writerows(rows)
print("wrote speed.csv (%d Python rows)" % len(rows))
