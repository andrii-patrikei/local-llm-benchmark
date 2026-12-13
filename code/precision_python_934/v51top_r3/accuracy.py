import csv, gmpy2, mpmath

# load reference (60 sig digits)
ref_str = []
with open("reference.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        ref_str.append(row["x"])

THRESH = 1e-6

def run_float():
    x = float("0.1")                      # parsed from the string "0.1"
    ref = [float(s) for s in ref_str]
    xs = [x]
    for n in range(399):
        x = 4 * x * (1 - x)
        xs.append(x)
    return xs, ref

def run_gmpy2(bits):
    gmpy2.get_context().precision = bits
    x = gmpy2.mpfr("0.1", bits)           # from the string, at target precision
    gmpy2.get_context().precision = 2048  # parse/compare at high precision
    ref = [gmpy2.mpfr(s, 2048) for s in ref_str]
    xs = [x]
    for n in range(399):
        x = 4 * x * (1 - x)
        xs.append(x)
    return xs, ref

def run_mpmath(bits):
    mp = mpmath.mp
    old = mp.prec
    mp.prec = bits
    x = mp.mpf("0.1")                     # from the string, at target precision
    mp.prec = 2048
    ref = [mp.mpf(s) for s in ref_str]
    xs = [x]
    for n in range(399):
        x = 4 * x * (1 - x)
        xs.append(x)
    mp.prec = old
    return xs, ref

import math
runs = [
    ("Python-float",  53,  run_float),
    ("Python-gmpy2", 128,  lambda: run_gmpy2(128)),
    ("Python-gmpy2", 256,  lambda: run_gmpy2(256)),
    ("Python-mpmath", 128, lambda: run_mpmath(128)),
    ("Python-mpmath", 256, lambda: run_mpmath(256)),
]

err_rows = []
acc_rows = []
summary = []
for lang, bits, fn in runs:
    xs, ref = fn()
    first_bad = None
    for n in range(400):
        if lang == "Python-float":
            err = abs(xs[n] - ref[n])
        elif lang == "Python-gmpy2":
            err = float(abs(xs[n] - ref[n]))
        else:
            err = float(abs(xs[n] - ref[n]))
        l10 = math.log10(err) if err > 0 else float("-inf")
        err_rows.append([lang, bits, n, l10 if err > 0 else "-inf"])
        if first_bad is None and err > THRESH:
            first_bad = n
    acc_rows.append([lang, bits, first_bad])
    summary.append((lang, bits, first_bad))

with open("errors.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["language", "bits", "step", "log10_abs_err"])
    w.writerows(err_rows)
with open("accuracy.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["language", "bits", "first_bad_step"])
    w.writerows(acc_rows)

for lang, bits, fb in summary:
    print(f"{lang:14s} bits={bits:3d}  first_bad_step={fb}")
print("expected from C++: double=36, 128bit=115, 256bit=242")
