import csv, os, time
import gmpy2, mpmath

def float_run(N):
    x = float('0.1')
    for i in range(N):
        x = 4.0 * x * (1.0 - x)
    return x

def gmpy2_run(bits, N):
    with gmpy2.context(precision=bits, round=gmpy2.RoundToNearest):
        x = gmpy2.mpfr('0.1', precision=bits)
        for i in range(N):
            x = 4 * x * (1 - x)
    return x

def mpmath_run(bits, N):
    old = mpmath.mp.prec
    mpmath.mp.prec = bits
    x = mpmath.mpf('0.1')
    for i in range(N):
        x = 4 * x * (1 - x)
    mpmath.mp.prec = old
    return x

configs = [
    ("Python-float",  53,  lambda N: float_run(N)),
    ("Python-gmpy2",  128, lambda N: gmpy2_run(128, N)),
    ("Python-gmpy2",  256, lambda N: gmpy2_run(256, N)),
    ("Python-mpmath", 128, lambda N: mpmath_run(128, N)),
    ("Python-mpmath", 256, lambda N: mpmath_run(256, N)),
]

TARGET = 3.0          # seconds per timed run
REPEATS = 3
rows = []
for lang, bits, fn in configs:
    # probe at N = 1e5
    t0 = time.perf_counter(); r = fn(100000); t1 = time.perf_counter()
    probe = t1 - t0
    assert r is not None
    # scale N so one run is ~TARGET seconds, capped at 30 s
    N = int(1e5 * TARGET / probe)
    N = int(float(f"{N:.2g}"))               # round to 2 significant digits
    if probe * N / 1e5 > 30:
        N = int(float(f"{30 * 1e5 / probe:.2g}"))
    # 3 timed repeats, keep best
    best = None
    for _ in range(REPEATS):
        t0 = time.perf_counter(); r = fn(N); t1 = time.perf_counter()
        assert r is not None                 # use the result so nothing is optimized away
        if best is None or t1 - t0 < best:
            best = t1 - t0
    ns = best / N * 1e9
    print(f"{lang} bits={bits}: probe(1e5)={probe*1e3:.1f} ms -> N={N:,}, best of {REPEATS} = {best:.3f} s, {ns:.1f} ns/step")
    rows.append([lang, bits, N, f"{best:.6f}", f"{ns:.2f}"])

def upsert(path, header, keycols, rows):
    existing = []
    if os.path.exists(path):
        with open(path) as f:
            existing = list(csv.reader(f))[1:]
    idx = [header.index(c) for c in keycols]
    newkeys = {tuple(str(r[i]) for i in idx) for r in rows}
    existing = [row for row in existing if tuple(str(row[i]) for i in idx) not in newkeys]
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(existing); w.writerows(rows)

upsert('speed.csv', ['language','bits','N','seconds','ns_per_step'], ['language','bits','N'], rows)
print("speed.csv written")
