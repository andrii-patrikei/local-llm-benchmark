"""Speed benchmark: logistic map steps at 53/128/256 bits.

Start with N=1e5, calibrate, scale N so each timed run is ~2.5 s (1-30 s range).
Same expression `x = 4*x*(1-x)` for all configs; x0 from string "0.1".
"""
import csv, os, sys, time
import gmpy2, mpmath

TARGET_S = 2.5
N0 = 100_000
NMAX = 100_000_000

def gmpy2_ctx(bits):
    c = gmpy2.get_context(); c.precision = bits; c.round = gmpy2.RoundToNearest
    gmpy2.set_context(c)

def run_float(N):
    x = float("0.1")
    for _ in range(N):
        x = 4.0 * x * (1.0 - x)
    return x

def run_gmpy2(bits, N):
    gmpy2_ctx(bits)
    x = gmpy2.mpfr("0.1")
    for _ in range(N):
        x = 4 * x * (1 - x)
    return x

def run_mpmath(bits, N):
    mpmath.mp.prec = bits
    x = mpmath.mpf("0.1")
    for _ in range(N):
        x = 4 * x * (1 - x)
    return x

configs = [
    ("Python-float",   53,  lambda N: run_float(N)),
    ("Python-gmpy2",  128,  lambda N: run_gmpy2(128, N)),
    ("Python-gmpy2",  256,  lambda N: run_gmpy2(256, N)),
    ("Python-mpmath", 128,  lambda N: run_mpmath(128, N)),
    ("Python-mpmath", 256,  lambda N: run_mpmath(256, N)),
]

print(f"Python {sys.version.split()[0]}, gmpy2 {gmpy2.version} (MPFR {gmpy2.mpfr_version()}), mpmath {mpmath.__version__}")
rows = []
for lang, bits, fn in configs:
    t0 = time.perf_counter(); fn(N0); t_cal = time.perf_counter() - t0
    est = t_cal / N0
    N = min(max(N0, int(TARGET_S / est)), NMAX)
    t0 = time.perf_counter(); fn(N); t = time.perf_counter() - t0
    ns = t * 1e9 / N
    rows.append((lang, bits, N, f"{t:.4f}", f"{ns:.1f}"))
    print(f"{lang:<14} {bits:>3} bits: calib {t_cal:6.3f}s @1e5 -> N={N:>12,}, "
          f"timed {t:5.2f}s, {ns:9.1f} ns/step")

exist = os.path.exists("speed.csv")
with open("speed.csv", "a" if exist else "w", newline="") as f:
    w = csv.writer(f)
    if not exist:
        w.writerow(["language", "bits", "N", "seconds", "ns_per_step"])
    w.writerows(rows)
print(f"speed.csv {'appended' if exist else 'created'} with {len(rows)} rows")
