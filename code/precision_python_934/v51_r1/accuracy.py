import csv, os, math
import gmpy2, mpmath

STEPS = 400
CTX = gmpy2.context(precision=2048)   # error-comparison context
gmpy2.set_context(CTX)

def run_gmpy2(bits):
    gmpy2.set_context(gmpy2.context(precision=bits))
    x = gmpy2.mpfr("0.1", bits)          # from the STRING "0.1"
    vals = [x]
    for _ in range(STEPS - 1):
        x = 4 * x * (1 - x)
        vals.append(x)
    gmpy2.set_context(CTX)
    return vals

def run_mpmath(bits):
    mpmath.mp.prec = bits
    x = mpmath.mpf("0.1")                # from the STRING "0.1"
    vals = [x]
    for _ in range(STEPS - 1):
        x = 4 * x * (1 - x)
        vals.append(x)
    return vals

def run_float():
    x = float("0.1")                     # from the STRING "0.1"
    vals = [x]
    for _ in range(STEPS - 1):
        x = 4 * x * (1 - x)
        vals.append(x)
    return vals

def to_mpfr2048(v):
    """Convert a run value to an exact-enough 2048-bit mpfr for comparison."""
    if isinstance(v, gmpy2.mpfr):
        return v                          # native (128/256-bit)
    if isinstance(v, float):
        return gmpy2.mpfr(v)              # exact (double fits in 2048 bits)
    # mpmath mpf -> 100-digit decimal string -> 2048-bit mpfr (err ~1e-100 rel)
    return gmpy2.mpfr(mpmath.nstr(v, 100, strip_zeros=False), 2048)

# ---- reference: gmpy2 @ 2048 bits ----
ref_vals = run_gmpy2(2048)
if not os.path.exists("reference.csv"):
    with open("reference.csv", "w", newline="") as f:
        f.write("step,x\n")
        for n, x in enumerate(ref_vals):
            f.write(f"{n},{x:.59e}\n")
    print("reference.csv created (2048-bit gmpy2, 60 sig digits)")
else:
    print("reference.csv exists, using it")
    ref_vals = None

# ---- runs ----
runs = [
    ("Python-float",  53,  run_float()),
    ("Python-gmpy2", 128,  run_gmpy2(128)),
    ("Python-gmpy2", 256,  run_gmpy2(256)),
    ("Python-mpmath", 128, run_mpmath(128)),
    ("Python-mpmath", 256, run_mpmath(256)),
]

err_rows, acc_rows = [], []
for lang, bits, vals in runs:
    first_bad = None
    for n, v in enumerate(vals):
        e = abs(to_mpfr2048(v) - ref_vals[n])      # context 2048
        ef = float(e)
        if first_bad is None and ef > 1e-6:
            first_bad = n
        err_rows.append((lang, bits, n, math.log10(ef)))
    acc_rows.append((lang, bits, first_bad if first_bad is not None else -1))
    print(f"{lang} @ {bits} bits: first_bad_step = {first_bad}")

# ---- write CSVs (append if they exist) ----
def append_csv(path, header, rows):
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(header)
        w.writerows(rows)

append_csv("errors.csv", ["language","bits","step","log10_abs_err"],
           [(l, b, s, f"{e:.10f}") for (l, b, s, e) in err_rows])
append_csv("accuracy.csv", ["language","bits","first_bad_step"], acc_rows)
print("errors.csv rows:", len(err_rows), " accuracy.csv rows:", len(acc_rows))
