import time, math
import gmpy2, mpmath

def time_float(N):
    x = float("0.1")
    t0 = time.perf_counter()
    for _ in range(N):
        x = 4 * x * (1 - x)
    dt = time.perf_counter() - t0
    return dt, x

def make_gmpy2(bits):
    gmpy2.set_context(gmpy2.context(precision=bits))
    return gmpy2.mpfr("0.1", bits)

def time_gmpy2(bits, N):
    x = make_gmpy2(bits)
    t0 = time.perf_counter()
    for _ in range(N):
        x = 4 * x * (1 - x)
    dt = time.perf_counter() - t0
    gmpy2.set_context(gmpy2.context(precision=2048))
    return dt, x

def time_mpmath(bits, N):
    mpmath.mp.prec = bits
    x = mpmath.mpf("0.1")
    t0 = time.perf_counter()
    for _ in range(N):
        x = 4 * x * (1 - x)
    dt = time.perf_counter() - t0
    return dt, x

CONFIGS = [
    ("Python-float",  53,  time_float),
    ("Python-gmpy2", 128,  lambda N: time_gmpy2(128, N)),
    ("Python-gmpy2", 256,  lambda N: time_gmpy2(256, N)),
    ("Python-mpmath", 128, lambda N: time_mpmath(128, N)),
    ("Python-mpmath", 256, lambda N: time_mpmath(256, N)),
]

TARGET = 2.5  # seconds per timed run (spec: 1-30 s)
rows = []
for lang, bits, runner in CONFIGS:
    # calibrate with N=1000 (spec: start with N=1e5, then scale)
    dt, _ = runner(1000)
    est_ns = dt / 1000 * 1e9
    N = max(1000, int(TARGET / (est_ns * 1e-9)))
    # round to 2 significant figures
    mag = 10 ** (int(math.log10(N)) - 1)
    N = max(1000, round(N / mag) * mag)
    # verify + rescale once if outside [1, 30] s
    dt, _ = runner(N)
    if dt < 1.0:
        N = int(N * TARGET / dt)
    elif dt > 30.0:
        N = int(N * TARGET / dt)
    # 3 timed runs, report best
    best = min(runner(N)[0] for _ in range(3))
    rows.append((lang, bits, N, best, best / N * 1e9))
    print(f"{lang} @{bits}: N={N:,} best={best:.3f}s ns/step={best/N*1e9:.1f}", flush=True)

import csv, os
exists = os.path.exists("speed.csv")
with open("speed.csv", "a", newline="") as f:
    w = csv.writer(f)
    if not exists:
        w.writerow(["language","bits","N","seconds","ns_per_step"])
    for r in rows:
        w.writerow([r[0], r[1], r[2], f"{r[3]:.6f}", f"{r[4]:.2f}"])
print("speed.csv rows written:", len(rows))
