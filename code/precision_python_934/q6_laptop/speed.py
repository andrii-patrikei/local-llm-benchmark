import csv, os, time, warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)  # gmpy2.local_context
import gmpy2
from gmpy2 import mpfr
import mpmath as mp

TARGET_SEC = 4.0   # aim for ~4 s per timed run (spec: 1-30 s)
REPS = 3

def speed_float(N):
    x = float("0.1")
    t0 = time.perf_counter()
    for _ in range(N):
        x = 4.0 * x * (1.0 - x)
    dt = time.perf_counter() - t0
    return dt, x

def make_gmpy2(prec):
    def run(N):
        with gmpy2.local_context(precision=prec):
            x = mpfr("0.1", prec)
            four, one = mpfr(4, prec), mpfr(1, prec)
            t0 = time.perf_counter()
            for _ in range(N):
                x = four * x * (one - x)
            dt = time.perf_counter() - t0
        return dt, x
    return run

def make_mpmath(prec):
    def run(N):
        with mp.workprec(prec):
            x = mp.mpf("0.1")
            four, one = mp.mpf(4), mp.mpf(1)
            t0 = time.perf_counter()
            for _ in range(N):
                x = four * x * (one - x)
            dt = time.perf_counter() - t0
        return dt, x
    return run

configs = [
    ("Python-float",  53,  speed_float),
    ("Python-gmpy2", 128,  make_gmpy2(128)),
    ("Python-gmpy2", 256,  make_gmpy2(256)),
    ("Python-mpmath", 128, make_mpmath(128)),
    ("Python-mpmath", 256, make_mpmath(256)),
]

rows = []
for lang, bits, run in configs:
    # probe to estimate ns/step
    N0 = 20000
    dt0, res = run(N0)
    est_ns = dt0 / N0 * 1e9
    N = max(10000, int(TARGET_SEC / est_ns * 1e9))
    N = int(round(N, -int(len(str(N)) - 2) or 1))  # 2 significant digits
    print(f"{lang} bits={bits}: probe {est_ns:.1f} ns/step -> N={N:,}")
    best = None
    for r in range(REPS):
        dt, res = run(N)
        assert res == res and abs(res) <= 1.0, "bad result"  # keep result used
        if best is None or dt < best[0]:
            best = (dt, res)
    dt, _ = best
    ns = dt / N * 1e9
    rows.append([lang, bits, N, f"{dt:.6f}", f"{ns:.2f}"])
    print(f"   best of {REPS}: {dt:.3f} s for N={N:,} -> {ns:.2f} ns/step (final x={float(res):.6g})")

exists = os.path.exists("speed.csv")
with open("speed.csv", "a", newline="") as f:
    w = csv.writer(f)
    if not exists:
        w.writerow(["language","bits","N","seconds","ns_per_step"])
    w.writerows(rows)
print("appended speed.csv with", len(rows), "rows")
