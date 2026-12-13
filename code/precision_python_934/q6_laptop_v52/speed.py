import time, json
import gmpy2, mpmath as mp

def run_float(N):
    x = 0.1
    for _ in range(N):
        x = 4.0 * x * (1.0 - x)
    return x

def run_gmpy2(p, N):
    with gmpy2.context(precision=p):
        x = gmpy2.mpfr("0.1")
        for _ in range(N):
            x = 4 * x * (1 - x)
    return x

def run_mpmath(p, N):
    mp.mp.prec = p
    four, one = mp.mpf(4), mp.mpf(1)
    x = mp.mpf("0.1")
    for _ in range(N):
        x = four * x * (one - x)
    return x

def timeit(fn, N, reps=3):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        r = fn(N)
        dt = time.perf_counter() - t0
        assert r is not None
        best = dt if best is None else min(best, dt)
    return best

configs = [("Python-float", 53, run_float),
           ("Python-gmpy2", 128, lambda N: run_gmpy2(128, N)),
           ("Python-gmpy2", 256, lambda N: run_gmpy2(256, N)),
           ("Python-mpmath", 128, lambda N: run_mpmath(128, N)),
           ("Python-mpmath", 256, lambda N: run_mpmath(256, N))]
TARGET = 5.0
out = []
for lang, bits, fn in configs:
    N = 100000 if lang != "Python-float" else 1000000
    t = timeit(fn, N, reps=1)
    if t < 1.0:
        N = int(N * TARGET / t)
    elif t > 30.0:
        N = int(N * 30.0 / t)
    t = timeit(fn, N, reps=3)
    ns = t / N * 1e9
    out.append({"language": lang, "bits": bits, "N": N, "seconds": t, "ns_per_step": ns})
    print(f"{lang} {bits} bits: N={N}, best of 3 = {t:.3f} s, {ns:.1f} ns/step", flush=True)
json.dump(out, open("tmp/speed.json", "w"))
