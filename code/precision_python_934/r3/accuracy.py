
import csv, math, sys
import gmpy2
import mpmath

STEPS = 400
THRESH = 1e-6

# ---------- reference: gmpy2 at 2048 bits ----------
ctx = gmpy2.get_context()
ctx.precision = 2048
ctx.round = gmpy2.RoundToNearest   # default, set explicitly (help(gmpy2.mpfr): 'N' = round to nearest)
ref = []
x = gmpy2.mpfr("0.1")              # from STRING, never from float
for n in range(STEPS):
    ref.append(x)
    x = 4 * x * (1 - x)            # (4*x)*(1-x), each op rounded to 2048 bits, round-to-nearest

# save reference.csv with 60 significant digits
with open("reference.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "x"])
    for n in range(STEPS):
        w.writerow([n, "%.60g" % ref[n]])

# ---------- independent cross-check 1: mpmath at 2048 bits, same iteration ----------
mp = mpmath.mp
mp.prec = 2048
xm = mp.mpf("0.1")
maxdiff = mp.mpf(0)
for n in range(STEPS):
    d = mp.fabs(xm - mp.mpf(ref[n].as_integer_ratio()[0]) / mp.mpf(ref[n].as_integer_ratio()[1]))
    # cheaper: compare against exact rational converted at 2048 bits
    if d > maxdiff:
        maxdiff = d
    xm = 4 * xm * (1 - xm)
print("cross-check mpmath-2048 vs gmpy2-2048 reference: max |diff| =", mp.nstr(maxdiff, 5))

# ---------- independent cross-check 2: closed form x_n = sin^2(2^n * arcsin(sqrt(x0))) ----------
mp.prec = 300
a = mp.sqrt(mp.mpf("0.1"))
theta = mp.asin(a)
maxd2 = mp.mpf(0)
for n in range(60):
    xn = mp.sin(2**n * theta)**2
    d = mp.fabs(xn - mp.mpf(ref[n].as_integer_ratio()[0]) / mp.mpf(ref[n].as_integer_ratio()[1]))
    if d > maxd2:
        maxd2 = d
print("cross-check closed form (300 bits, n<60) vs reference: max |diff| =", mp.nstr(maxd2, 3))

# ---------- helper: exact conversion gmpy2 mpfr -> mpmath mpf at 2048 bits ----------
def to_mpf(v):
    num, den = v.as_integer_ratio()
    with mp.workdps(700):
        return mp.mpf(num) / mp.mpf(den)

ref_mpf = [to_mpf(v) for v in ref]   # single reference for mpmath runs too

# ---------- runs ----------
runs = {}  # name -> list of log10_abs_err per step, and first_bad_step

# 1) plain float (53 bits)
x = float("0.1")  # from the STRING "0.1", parsed to the nearest double (53 bits)
errs = []
first_bad = None
ctx.precision = 2048  # exact difference vs the reference and log10
ctx.round = gmpy2.RoundToNearest
for n in range(STEPS):
    e = abs(gmpy2.mpfr(x) - ref[n])  # mpfr(double) is exact; diff accurate to ~2^-2048
    if e > THRESH and first_bad is None:
        first_bad = n
    errs.append(float(gmpy2.log10(e)) if not e.is_zero() else None)
    x = 4 * x * (1 - x)
runs["Python-float/53"] = (53, errs, first_bad)

# 2) gmpy2 at 128 and 256 bits
for bits in (128, 256):
    ctx.precision = bits
    ctx.round = gmpy2.RoundToNearest
    x = gmpy2.mpfr("0.1")
    errs = []
    first_bad = None
    for n in range(STEPS):
        e = abs(x - ref[n])
        if e > THRESH and first_bad is None:
            first_bad = n
        # log10 at the run precision is ample for plotting (rel. err ~2^-bits on values ~40)
        errs.append(float(gmpy2.log10(e)) if not e.is_zero() else None)
        x = 4 * x * (1 - x)
    runs[f"Python-gmpy2/{bits}"] = (bits, errs, first_bad)

# 3) mpmath at prec 128 and 256 bits
for bits in (128, 256):
    mp.prec = bits
    x = mp.mpf("0.1")
    errs = []
    first_bad = None
    for n in range(STEPS):
        e = mp.fabs(x - ref_mpf[n])
        if e > THRESH and first_bad is None:
            first_bad = n
        if e == 0:
            errs.append(None)
        else:
            with mp.workprec(512):
                errs.append(float(mp.log10(e)))
        x = 4 * x * (1 - x)
    runs[f"Python-mpmath/{bits}"] = (bits, errs, first_bad)

# ---------- report ----------
print("\nfirst step with |x-ref| > 1e-6:")
for k, (bits, errs, fb) in runs.items():
    print(f"  {k:22s} bits={bits:4d}  first_bad_step={fb}")
    zeros = sum(1 for e in errs if e is None)
    if zeros:
        print(f"    note: {zeros} steps with exactly zero error (log10 omitted)")

# ---------- write CSVs (append if exist) ----------
import os
def upsert_rows(path, header, rows, our_langs):
    """Append rows; if the file exists, first drop any previous rows of OUR languages
    (keeps other languages' rows, makes re-runs idempotent)."""
    existing = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            r = list(csv.reader(f))
        if r and r[0] == header:
            existing = [row for row in r[1:] if row and not any(row[0].startswith(p) for p in our_langs)]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(existing)
        w.writerows(rows)

err_rows = []
for k, (bits, errs, fb) in runs.items():
    lang, b = k.split("/") if "/" in k else (k, bits)
    for n, e in enumerate(errs):
        if e is None:
            continue  # zero error -> log10 undefined; none expected
        err_rows.append([lang, b, n, "%.10g" % float(e)])
upsert_rows("errors.csv", ["language", "bits", "step", "log10_abs_err"], err_rows,
            ["Python-float", "Python-gmpy2", "Python-mpmath"])

acc_rows = [[k.split("/")[0] if "/" in k else k,
             str(bits), str(fb)] for k, (bits, errs, fb) in runs.items()]
upsert_rows("accuracy.csv", ["language", "bits", "first_bad_step"], acc_rows,
             ["Python-float", "Python-gmpy2", "Python-mpmath"])

print("\nwrote errors.csv (%d rows) and accuracy.csv (%d rows)" % (len(err_rows), len(acc_rows)))
