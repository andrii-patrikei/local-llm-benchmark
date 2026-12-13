"""Speed: logistic map, N steps per config, best of 3 timed runs. ns/step reported."""
import gmpy2, mpmath, csv, os, time

def run_float(N):
    x = float("0.1")                      # string parsed at 53 bits
    for _ in range(N):
        x = 4.0 * x * (1.0 - x)
    return x

def run_gmpy2(bits, N):
    c = gmpy2.get_context(); c.precision = bits; c.round = gmpy2.RoundToNearest
    x = gmpy2.mpfr("0.1", precision=bits)
    for _ in range(N):
        x = 4 * x * (1 - x)
    return float(x)

def run_mpmath(bits, N):
    oldp = mpmath.mp.prec; mpmath.mp.prec = bits
    x = mpmath.mpf("0.1")
    for _ in range(N):
        x = 4 * x * (1 - x)
    mpmath.mp.prec = oldp
    return float(x)

configs = [
    ("Python-float",   53,  lambda N: run_float(N)),
    ("Python-gmpy2",  128,  lambda N: run_gmpy2(128, N)),
    ("Python-gmpy2",  256,  lambda N: run_gmpy2(256, N)),
    ("Python-mpmath", 128,  lambda N: run_mpmath(128, N)),
    ("Python-mpmath", 256,  lambda N: run_mpmath(256, N)),
]

TARGET, REPEATS, CAL_N = 2.5, 3, 100000
new_file = not os.path.exists("speed.csv")
rows = []
for lang, bits, fn in configs:
    t0 = time.perf_counter(); r = fn(CAL_N); t_cal = time.perf_counter() - t0
    ns_cal = t_cal * 1e9 / CAL_N
    N = CAL_N
    if t_cal < 1.0:                      # scale up so a timed run takes 1-30 s
        N = min(200000000, max(CAL_N, int(round(CAL_N * TARGET / t_cal))))
    best = None
    for _ in range(REPEATS):
        t0 = time.perf_counter(); r = fn(N); dt = time.perf_counter() - t0
        if best is None or dt < best:
            best = dt
    rows.append((lang, bits, N, best, best * 1e9 / N))
    print(f"{lang:15s} {bits:3d} bits | calib {ns_cal:8.1f} ns/step | N={N:>9,} "
          f"| best {best:.3f} s -> {best*1e9/N:8.1f} ns/step | x(N)={r:.12f}")

with open("speed.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new_file:
        w.writerow(["language", "bits", "N", "seconds", "ns_per_step"])
    for lang, bits, N, sec, ns in rows:
        w.writerow([lang, bits, N, f"{sec:.6f}", f"{ns:.2f}"])
print("speed.csv written")
