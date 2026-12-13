"""Stage 2: speed benchmark. speed.csv: language,bits,N,seconds,ns_per_step."""
import csv, os, time
import gmpy2, mpmath

TARGET_S = 2.5      # aim for ~2.5 s per timed run (requirement: 1-30 s)
REPEATS = 3

def run_float(N):
    x = float("0.1")
    for _ in range(N):
        x = 4.0*x*(1.0 - x)
    return x

def make_gmpy2(bits):
    def run(N):
        ctx = gmpy2.context(precision=bits)
        with ctx:
            x = gmpy2.mpfr("0.1")     # from STRING at target precision
            for _ in range(N):
                x = 4*x*(1 - x)
        return x
    return run

def make_mpmath(bits):
    def run(N):
        old = mpmath.mp.prec
        mpmath.mp.prec = bits
        x = mpmath.mpf("0.1")         # from STRING at target precision
        for _ in range(N):
            x = 4*x*(1 - x)
        mpmath.mp.prec = old
        return x
    return run

def time_run(fn, N):
    t0 = time.perf_counter()
    res = fn(N)
    return time.perf_counter() - t0, res

def main():
    configs = [("Python-float", 53, run_float),
               ("Python-gmpy2", 128, make_gmpy2(128)),
               ("Python-gmpy2", 256, make_gmpy2(256)),
               ("Python-mpmath", 128, make_mpmath(128)),
               ("Python-mpmath", 256, make_mpmath(256))]
    rows = []
    for lang, bits, fn in configs:
        # probe: start with N = 1e5, then scale
        probe_N = 100_000
        t, _ = time_run(fn, probe_N)
        est_ns = t*1e9/probe_N
        N = max(1_000, int(round(TARGET_S*1e9/est_ns / 100))*100)   # round to 100
        best = None
        for r in range(REPEATS):
            t, res = time_run(fn, N)
            if best is None or t < best:
                best = t
        ns = best*1e9/N
        rows.append((lang, bits, N, repr(best), repr(ns)))
        print(f"{lang} bits={bits}: probe {t:.3f}s/1e5 -> est {est_ns:.0f} ns/step; "
              f"N={N:,} best={best:.3f}s -> {ns:.1f} ns/step (last x={str(res)[:20]}...)")

    exists = os.path.exists("speed.csv")
    with open("speed.csv", "a", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["language","bits","N","seconds","ns_per_step"])
        w.writerows(rows)
    print("speed.csv updated" + (" (appended)" if exists else " (created)"))

if __name__ == "__main__":
    main()
