import csv, os
from decimal import Decimal, getcontext
import gmpy2, mpmath as mp
import numpy as np

STEPS = 400
getcontext().prec = 80

# ---- reference: 2048 bits, x0 from string "0.1" ----
with gmpy2.context(precision=2048):
    x = gmpy2.mpfr("0.1")
    ref = [x]
    for _ in range(STEPS - 1):
        x = 4 * x * (1 - x)
        ref.append(x)

def mpfr_to_str60(r):
    n, d = r.as_integer_ratio()          # exact
    return "{:.60e}".format(Decimal(int(n)) / Decimal(int(d)))

ref_f = np.array([float(r) for r in ref])

with open("reference.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["step", "x"])
    for n_, r in enumerate(ref):
        w.writerow([n_, mpfr_to_str60(r)])

def first_bad(vals, tol=1e-6):
    for n_, v in enumerate(vals):
        if abs(v - ref_f[n_]) > tol:
            return n_
    return -1

runs = {}
x = 0.1                                   # plain float
vals = [x]
for _ in range(STEPS - 1):
    x = 4.0 * x * (1.0 - x)
    vals.append(x)
runs[("Python-float", 53)] = np.array(vals)

for p in (128, 256):                     # gmpy2
    with gmpy2.context(precision=p):
        x = gmpy2.mpfr("0.1")
        vals = [float(x)]
        for _ in range(STEPS - 1):
            x = 4 * x * (1 - x)
            vals.append(float(x))
    runs[("Python-gmpy2", p)] = np.array(vals)

for p in (128, 256):                     # mpmath
    mp.mp.prec = p
    x = mp.mpf("0.1")
    four, one = mp.mpf(4), mp.mpf(1)
    vals = [float(x)]
    for _ in range(STEPS - 1):
        x = four * x * (one - x)
        vals.append(float(x))
    runs[("Python-mpmath", p)] = np.array(vals)

for (lang, p), v in runs.items():
    err = np.abs(v - ref_f)
    print(f"{lang} {p} bits: first_bad_step={first_bad(v)}, err[200]={err[200]:.3e}")
    np.save(f"tmp/err_{lang}_{p}.npy", err)
np.save("tmp/ref_f.npy", ref_f)
