import csv, os, time, gmpy2, mpmath

TARGET = 2.5  # seconds per timed run (must be 1-30 s)
REPEATS = 3

def t_float(N):
    x = 0.1
    t0 = time.perf_counter()
    for _ in range(N):
        x = 4 * x * (1 - x)
    return time.perf_counter() - t0, x

def t_gmpy2(bits, N):
    gmpy2.get_context().precision = bits
    x = gmpy2.mpfr("0.1", bits)
    t0 = time.perf_counter()
    for _ in range(N):
        x = 4 * x * (1 - x)
    return time.perf_counter() - t0, x

def t_mpmath(bits, N):
    mp = mpmath.mp; old = mp.prec
    mp.prec = bits
    x = mp.mpf("0.1")
    t0 = time.perf_counter()
    for _ in range(N):
        x = 4 * x * (1 - x)
    mp.prec = old
    return time.perf_counter() - t0, x

configs = [
    ("Python-gmpy2",  53, t_gmpy2),
    ("Python-gmpy2", 128, t_gmpy2),
    ("Python-gmpy2", 256, t_gmpy2),
    ("Python-mpmath", 53, t_mpmath),
    ("Python-mpmath", 128, t_mpmath),
    ("Python-mpmath", 256, t_mpmath),
]

new_file = not os.path.exists("speed.csv")
rows = []
for lang, bits, fn in configs:
    # probe at N=1e5, then scale so one run ~TARGET seconds
    dt, _ = fn(bits, 100000) if fn is not t_float else fn(100000)
    ns = dt / 1e5 * 1e9
    N = int(round(TARGET / ns * 1e9))
    N = max(100000, N)
    N = int(float(f"{N:.2g}"))  # 2 significant figures
    best = None
    for _ in range(REPEATS):
        dt, x = fn(bits, N)
        if best is None or dt < best:
            best = dt
    rows.append([lang, bits, N, f"{best:.4f}", f"{best/N*1e9:.1f}"])
    print(f"{lang:14s} bits={bits:3d}  N={N:>10,d}  best={best:.3f}s  {best/N*1e9:8.1f} ns/step  (last x={str(x)[:14]})")

with open("speed.csv", "w" if new_file else "a", newline="") as f:
    w = csv.writer(f)
    if new_file:
        w.writerow(["language", "bits", "N", "seconds", "ns_per_step"])
    w.writerows(rows)
print("speed.csv updated")
