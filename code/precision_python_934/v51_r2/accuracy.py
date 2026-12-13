
import csv, math, gmpy2, mpmath

STEPS = 400

# ---------- References at 2048 bits, x0 from STRING "0.1" ----------
ctx = gmpy2.get_context()
ctx.precision = 2048
ctx.round = gmpy2.RoundToNearest          # = 0, MPFR default
ref = []
x = gmpy2.mpfr("0.1", precision=2048)
four = gmpy2.mpfr(4)
for n in range(STEPS):
    ref.append(x)
    x = four * x * (1 - x)

with open("reference.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "x"])
    for n, v in enumerate(ref):
        w.writerow([n, format(v, ".59e")])   # 60 significant digits

# mpmath reference at 2048 bits (for exact errors of mpmath runs)
mpmath.mp.prec = 2048
refm = []
x = mpmath.mpf("0.1")
for n in range(STEPS):
    refm.append(x)
    x = 4 * x * (1 - x)

# verify the two references are bit-identical (exact integer comparison)
def scaled_gmp(v, K):
    m, e = v.as_mantissa_exp()
    return int(m) << (K + int(e))
mpmath.mp.prec = 4200
def scaled_mp(v, K):
    return int(v * mpmath.mpf(2)**K)
assert all(scaled_gmp(ref[n], 2100) == scaled_mp(refm[n], 2100) for n in range(STEPS))
print("references gmpy2-2048 == mpmath-2048 exactly: True")

# ---------- runs ----------
def run_gmpy2(bits):
    ctx = gmpy2.get_context()
    ctx.precision = bits
    ctx.round = gmpy2.RoundToNearest
    out = []
    x = gmpy2.mpfr("0.1", precision=bits)     # from the STRING, at target precision
    four = gmpy2.mpfr(4)
    for n in range(STEPS):
        out.append(x)
        x = four * x * (1 - x)
    return out

def run_mpmath(bits):
    mpmath.mp.prec = bits
    out = []
    x = mpmath.mpf("0.1")                     # from the STRING, at target precision
    for n in range(STEPS):
        out.append(x)
        x = 4 * x * (1 - x)
    return out

def run_float():
    out = []
    x = 0.1                                   # plain double
    for n in range(STEPS):
        out.append(x)
        x = 4.0 * x * (1.0 - x)
    return out

runs = [
    ("Python-float",  53,  run_float()),
    ("Python-gmpy2", 128,  run_gmpy2(128)),
    ("Python-gmpy2", 256,  run_gmpy2(256)),
    ("Python-mpmath", 128, run_mpmath(128)),
    ("Python-mpmath", 256, run_mpmath(256)),
]

TH_g = gmpy2.mpfr("0.000001")
TH_m = mpmath.mpf("0.000001")
err_rows, acc_rows = [], []
for lang, bits, vals in runs:
    first_bad = None
    for n in range(STEPS):
        v = vals[n]
        if lang == "Python-mpmath":
            mpmath.mp.prec = 2100                       # difference is exact here
            d = abs(v - refm[n])
            bad = d > TH_m
            if d == 0:
                log10e = float("-inf")
            else:
                mpmath.mp.prec = 30
                log10e = float(mpmath.log10(d))
        elif lang == "Python-float":
            ctx.precision = 2100
            d = abs(gmpy2.mpfr(v) - ref[n])             # exact: double -> mpfr is exact
            bad = d > TH_g
            if d == 0:
                log10e = float("-inf")
            else:
                log10e = float(ctx.log10(d))
        else:
            ctx.precision = 2100
            d = abs(v - ref[n])                         # v is mpfr at <=256 bits, exact
            bad = d > TH_g
            if d == 0:
                log10e = float("-inf")
            else:
                log10e = float(ctx.log10(d))
        err_rows.append([lang, bits, n, repr(log10e)])
        if bad and first_bad is None:
            first_bad = n
    acc_rows.append([lang, bits, first_bad if first_bad is not None else -1])
    print(f"{lang} bits={bits}: first_bad_step={first_bad}")

zeros = sum(1 for r in err_rows if r[3] == "-inf")
print("zero-error (-inf) entries:", zeros)

with open("errors.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["language", "bits", "step", "log10_abs_err"])
    w.writerows(err_rows)
with open("accuracy.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["language", "bits", "first_bad_step"])
    w.writerows(acc_rows)
print("wrote reference.csv, errors.csv, accuracy.csv")
