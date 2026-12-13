
"""Step 2: speed benchmark. Calibrate at N=1e5, scale N so each timed run ~2.5 s,
3 repeats, report best. Accumulator s prevents dead-code elimination."""
import csv, os, time, gmpy2, mpmath

ctx = gmpy2.get_context()
mp = mpmath.mp
TARGET_SEC = 2.5
CAL_N = 100000

def run_float(N):
    x = float("0.1"); four, one = 4.0, 1.0
    s = 0.0
    for _ in range(N):
        x = four * x * (one - x)
        s += x
    return s

def run_gmpy2(N, p):
    ctx.precision = p
    x = gmpy2.mpfr("0.1")
    four, one = gmpy2.mpfr(4), gmpy2.mpfr(1)
    s = gmpy2.mpfr(0)
    for _ in range(N):
        x = four * x * (one - x)
        s += x
    return s

def run_mpmath(N, p):
    mp.prec = p
    x = mp.mpf("0.1")
    four, one = mp.mpf(4), mp.mpf(1)
    s = mp.mpf(0)
    for _ in range(N):
        x = four * x * (one - x)
        s += x
    return s

configs = [
    ("Python-float", 53, lambda N: run_float(N)),
    ("Python-gmpy2", 128, lambda N: run_gmpy2(N, 128)),
    ("Python-gmpy2", 256, lambda N: run_gmpy2(N, 256)),
    ("Python-mpmath", 128, lambda N: run_mpmath(N, 128)),
    ("Python-mpmath", 256, lambda N: run_mpmath(N, 256)),
]

rows = []
for lang, bits, fn in configs:
    # calibration run at N = 1e5
    t0 = time.perf_counter(); fn(CAL_N); cal = time.perf_counter() - t0
    est_ns = cal / CAL_N * 1e9
    N = max(10000, int(TARGET_SEC * 1e9 / est_ns))
    # 3 timed repeats, take best
    best = min(( (lambda: (time.perf_counter(), fn(N), time.perf_counter()))() for _ in range(3)),
               key=lambda t: t[2] - t[0])
    secs = best[2] - best[0]
    ns = secs / N * 1e9
    print("%-14s bits=%3d  calib: %.1f ms/1e5 steps (%.0f ns/step est) -> N=%d, best of 3: %.3f s, %.2f ns/step" %
          (lang, bits, cal*1e3, est_ns, N, secs, ns))
    rows.append([lang, bits, N, "%.6f" % secs, "%.2f" % ns])

exists = os.path.exists("speed.csv")
with open("speed.csv", "a", newline="") as f:
    w = csv.writer(f)
    if not exists:
        w.writerow(["language", "bits", "N", "seconds", "ns_per_step"])
    w.writerows(rows)
print("speed.csv %s (%d rows)" % ("appended" if exists else "created", len(rows)))
