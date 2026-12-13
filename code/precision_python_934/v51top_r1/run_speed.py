import csv, os, time
import gmpy2
import mpmath

def run_float(N):
    x = float('0.1')
    for _ in range(N):
        x = 4 * x * (1 - x)
    return x

def run_gmpy2(N, P):
    with gmpy2.context(precision=P):
        x = gmpy2.mpfr('0.1')
        for _ in range(N):
            x = 4 * x * (1 - x)
    return x

def run_mpmath(N, P):
    mp = mpmath.mp
    old = mp.prec
    mp.prec = P
    x = mp.mpf('0.1')
    for _ in range(N):
        x = 4 * x * (1 - x)
    mp.prec = old
    return x

# (language, bits, N, runner)  N chosen from calibration so one run ~2 s
configs = [
    ('Python-float',   53,  100_000_000, run_float),
    ('Python-gmpy2',   53,   10_000_000, lambda N: run_gmpy2(N, 53)),
    ('Python-gmpy2',  128,  10_000_000, lambda N: run_gmpy2(N, 128)),
    ('Python-gmpy2',  256,  10_000_000, lambda N: run_gmpy2(N, 256)),
    ('Python-mpmath',  53,    2_000_000, lambda N: run_mpmath(N, 53)),
    ('Python-mpmath', 128,    2_000_000, lambda N: run_mpmath(N, 128)),
    ('Python-mpmath', 256,    2_000_000, lambda N: run_mpmath(N, 256)),
]

REPS = 3
rows = []
for lang, bits, N, fn in configs:
    best = None
    for rep in range(REPS):
        t0 = time.perf_counter()
        r = fn(N)
        dt = time.perf_counter() - t0
        assert r is not None
        best = dt if best is None else min(best, dt)
    ns = best / N * 1e9
    rows.append([lang, bits, N, f'{best:.4f}', f'{ns:.2f}'])
    print(f'{lang:14s} bits={bits:3d} N={N:>10d}  best of {REPS}: {best:6.3f} s  -> {ns:8.2f} ns/step')

new = not os.path.exists('speed.csv')
with open('speed.csv', 'a', newline='') as f:
    w = csv.writer(f)
    if new:
        w.writerow(['language', 'bits', 'N', 'seconds', 'ns_per_step'])
    w.writerows(rows)
print(f'speed.csv {"created" if new else "appended"} ({len(rows)} rows)')
