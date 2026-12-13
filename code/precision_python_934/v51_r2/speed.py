
import csv, time, gmpy2, mpmath

def time_float(N):
    x = 0.1
    t0 = time.perf_counter()
    for _ in range(N):
        x = 4.0 * x * (1.0 - x)
    return time.perf_counter() - t0, x

def make_gmpy2(bits):
    ctx = gmpy2.get_context()
    ctx.precision = bits
    ctx.round = gmpy2.RoundToNearest
    return ctx

def time_gmpy2(bits, N):
    ctx = make_gmpy2(bits)
    four = gmpy2.mpfr(4)
    x = gmpy2.mpfr("0.1", precision=bits)
    t0 = time.perf_counter()
    for _ in range(N):
        x = four * x * (1 - x)
    return time.perf_counter() - t0, x

def time_mpmath(bits, N):
    mpmath.mp.prec = bits
    x = mpmath.mpf("0.1")
    t0 = time.perf_counter()
    for _ in range(N):
        x = 4 * x * (1 - x)
    return time.perf_counter() - t0, x

configs = [
    ("Python-float",  53,  time_float),
    ("Python-gmpy2", 128,  lambda N: time_gmpy2(128, N)),
    ("Python-gmpy2", 256,  lambda N: time_gmpy2(256, N)),
    ("Python-mpmath", 128, lambda N: time_mpmath(128, N)),
    ("Python-mpmath", 256, lambda N: time_mpmath(256, N)),
]

rows = []
for lang, bits, fn in configs:
    # calibrate with N = 1e5
    t_cal, _ = fn(100_000)
    per_step = t_cal / 100_000
    # scale so a run takes ~2.5 s, clamp N to [1e5, 2e8]
    N = int(2.5 / per_step)
    N = max(100_000, min(N, 200_000_000))
    best = None
    for rep in range(3):
        t, x = fn(N)
        if best is None or t < best[0]:
            best = (t, x)
    t_best, x = best
    ns = t_best / N * 1e9
    rows.append([lang, bits, N, f"{t_best:.6f}", f"{ns:.2f}"])
    print(f"{lang} bits={bits}: calib={t_cal*1e6:.1f}us/1e5 steps, N={N}, "
          f"best={t_best:.3f}s, {ns:.1f} ns/step, final x={x!r:.60}")

with open("speed.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["language", "bits", "N", "seconds", "ns_per_step"])
    w.writerows(rows)
print("wrote speed.csv")
