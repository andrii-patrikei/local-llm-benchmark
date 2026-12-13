"""Python high-precision logistic-map benchmark: gmpy2 vs mpmath vs float.

Map: x(n+1) = 4*x(n)*(1-x(n)), x(0) = 0.1 (from STRING), steps 0..399.
Evaluation order kept identical in all impls: t = 4*x ; x = t*(1-x).
Layout notes: CSVs are row-major text; reference.csv columns step,x.
"""
import csv, math, os, sys, time
from decimal import Decimal, getcontext
import gmpy2, mpmath

getcontext().prec = 1000
STEPS = 400
X0_STR = "0.1"
TOL = Decimal("1e-6")

def mpfr_to_decimal(v):
    """Exact decimal value of a gmpy2.mpfr (prec 1000 keeps >= 2048-bit ref exact)."""
    num, den = v.as_integer_ratio()
    return Decimal(int(num)) / Decimal(int(den))

def mpf_to_decimal(v):
    """Exact decimal value of an mpmath.mpf via its (sign, man, exp, bc) tuple."""
    sign, man, exp, _bc = v._mpf_
    d = Decimal(int(man))
    d = -d if sign else d
    return d * (Decimal(2) ** exp)

def run_gmpy2(bits, steps):
    gmpy2.get_context().precision = bits          # ops round at `bits`, mode = round-to-nearest (default 0)
    x = gmpy2.mpfr(X0_STR, bits)                  # x0 from STRING at target precision
    four, one = gmpy2.mpfr(4), gmpy2.mpfr(1)      # exact constants
    out = []
    for _ in range(steps + 1):
        out.append(x)
        t = four * x
        x = t * (one - x)
    return out

def run_mpmath(bits, steps):
    old = mpmath.mp.prec
    mpmath.mp.prec = bits
    x = mpmath.mpf(X0_STR)                        # from STRING at target precision
    out = []
    for _ in range(steps + 1):
        out.append(x)
        t = mpmath.mpf(4) * x
        x = t * (mpmath.mpf(1) - x)
    mpmath.mp.prec = old
    return out

def run_float(steps):
    x = float(X0_STR)                             # double = 53 bits
    out = []
    for _ in range(steps + 1):
        out.append(x)
        t = 4.0 * x
        x = t * (1.0 - x)
    return out

def dec_list(vals, kind):
    if kind == "float":
        return [Decimal(v) for v in vals]         # Decimal(float) is exact
    if kind == "gmpy2":
        return [mpfr_to_decimal(v) for v in vals]
    return [mpf_to_decimal(v) for v in vals]

def append_csv(path, header, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)

def main():
    log = []
    # ---------- 2. reference ----------
    if os.path.exists("reference.csv"):
        with open("reference.csv") as f:
            ref_rows = list(csv.DictReader(f))
        ref = [Decimal(r["x"]) for r in ref_rows]
        log.append(f"reference.csv exists: using it ({len(ref)} rows)")
    else:
        vals = run_gmpy2(2048, STEPS)
        ref = dec_list(vals, "gmpy2")
        with open("reference.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["step", "x"])
            for n, v in enumerate(vals):
                w.writerow([n, f"{mpfr_to_decimal(v):.59e}"])   # 60 significant digits
        log.append("reference.csv created: gmpy2 at 2048 bits, 400 steps, 60 sig digits")

    # ---------- 3. accuracy ----------
    runs = [("Python-float", 53, run_float(STEPS), "float"),
            ("Python-gmpy2", 128, run_gmpy2(128, STEPS), "gmpy2"),
            ("Python-gmpy2", 256, run_gmpy2(256, STEPS), "gmpy2"),
            ("Python-mpmath", 128, run_mpmath(128, STEPS), "mpmath"),
            ("Python-mpmath", 256, run_mpmath(256, STEPS), "mpmath")]
    err_rows, acc_rows = [], []
    curves = {}
    for lang, bits, vals, kind in runs:
        decs = dec_list(vals, kind)
        first_bad = None
        curve = []
        for n in range(STEPS + 1):
            e = abs(decs[n] - ref[n])
            if e == 0:
                curve.append(None)
            else:
                lg = e.log10()
                curve.append(float(lg))
                err_rows.append([lang, bits, n, f"{lg:.6f}"])
            if first_bad is None and e > TOL:
                first_bad = n
        acc_rows.append([lang, bits, first_bad if first_bad is not None else ""])
        curves[(lang, bits)] = curve
        log.append(f"{lang} {bits} bits: first step |err|>1e-6 -> {first_bad}")

    append_csv("errors.csv", ["language", "bits", "step", "log10_abs_err"], err_rows)
    append_csv("accuracy.csv", ["language", "bits", "first_bad_step"], acc_rows)

    # comparison vs other languages at step 200 (only if such rows pre-exist)
    others = {}
    for path in ("errors.csv",):
        with open(path) as f:
            for r in csv.DictReader(f):
                if not r["language"].startswith("Python-") and int(r["step"]) == 200:
                    others[r["language"]] = float(r["log10_abs_err"])
    if others:
        py256 = curves[("Python-gmpy2", 256)][200]
        for lang, lg in others.items():
            log.append(f"step 200: gmpy2-256 log10err={py256:.3f} vs {lang} {lg:.3f}, |diff|={abs(py256-lg):.3f}")
    else:
        log.append("no other-language rows in errors.csv -> step-200 comparison skipped")

    # ---------- 4. speed ----------
    def time_gmpy2(bits, N):
        gmpy2.get_context().precision = bits
        four, one, x = gmpy2.mpfr(4), gmpy2.mpfr(1), gmpy2.mpfr(X0_STR, bits)
        t0 = time.perf_counter()
        for _ in range(N):
            t = four * x
            x = t * (one - x)
        return time.perf_counter() - t0, x

    def time_mpmath(bits, N):
        old = mpmath.mp.prec; mpmath.mp.prec = bits
        four, one, x = mpmath.mpf(4), mpmath.mpf(1), mpmath.mpf(X0_STR)
        t0 = time.perf_counter()
        for _ in range(N):
            t = four * x
            x = t * (one - x)
        mpmath.mp.prec = old
        return time.perf_counter() - t0, x

    def time_float(N):
        x = 0.1
        t0 = time.perf_counter()
        for _ in range(N):
            t = 4.0 * x
            x = t * (1.0 - x)
        return time.perf_counter() - t0, x

    speed_rows = []
    for name, bits, fn in [("Python-float", 53, time_float),
                           ("Python-gmpy2", 128, lambda N: time_gmpy2(128, N)),
                           ("Python-gmpy2", 256, lambda N: time_gmpy2(256, N)),
                           ("Python-mpmath", 128, lambda N: time_mpmath(128, N)),
                           ("Python-mpmath", 256, lambda N: time_mpmath(256, N))]:
        N = 100_000
        dt, res = fn(N)
        if dt < 1.0:                       # scale up toward ~2 s, keep each run 1..30 s
            N = max(N, min(int(N * 2.0 / dt), 500_000_000))
        elif dt > 30.0:
            N = max(10_000, int(N * 2.0 / dt))
        best = min(fn(N)[0] for _ in range(3))   # 3 repeats, report best; result used (res) so loop can't be removed
        speed_rows.append([name, bits, N, f"{best:.6f}", f"{best / N * 1e9:.2f}"])
        log.append(f"speed {name} {bits} bits: N={N}, best={best:.3f}s, {best/N*1e9:.1f} ns/step (last x={float(res):.6f})")
    append_csv("speed.csv", ["language", "bits", "N", "seconds", "ns_per_step"], speed_rows)

    with open("tmp/bench_log.txt", "w") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))

if __name__ == "__main__":
    main()
