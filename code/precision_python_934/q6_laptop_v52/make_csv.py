import csv, json, os
import gmpy2
import numpy as np

STEPS = 400
with gmpy2.context(precision=2048):
    x = gmpy2.mpfr("0.1"); ref = [x]
    for _ in range(STEPS - 1):
        x = 4 * x * (1 - x); ref.append(x)

def to_mpfr_exact(v):
    """Exact mpmath mpf -> gmpy2.mpfr at 2048 bits via internal tuple."""
    s, man, exp, bc = v._mpf_
    r = gmpy2.mpfr(int(man)) * gmpy2.mpfr(2) ** exp  # exact power-of-2 scaling
    return -r if s else r

def runs():
    x = 0.1; fv = [gmpy2.mpfr(x)]
    for _ in range(STEPS - 1):
        x = 4.0 * x * (1.0 - x); fv.append(gmpy2.mpfr(x))
    yield ("Python-float", 53, fv)
    for p in (128, 256):
        with gmpy2.context(precision=p):
            x = gmpy2.mpfr("0.1"); v = [x]
            for _ in range(STEPS - 1):
                x = 4 * x * (1 - x); v.append(x)
        yield ("Python-gmpy2", p, v)
    import mpmath as mp
    for p in (128, 256):
        mp.mp.prec = p
        four, one = mp.mpf(4), mp.mpf(1)
        x = mp.mpf("0.1"); v = [x]
        for _ in range(STEPS - 1):
            x = four * x * (one - x); v.append(x)
        with gmpy2.context(precision=2048):
            v = [to_mpfr_exact(t) for t in v]
        yield ("Python-mpmath", p, v)

def new(path, header):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)

new("errors.csv", ["language", "bits", "step", "log10_abs_err"])
new("accuracy.csv", ["language", "bits", "first_bad_step"])
new("speed.csv", ["language", "bits", "N", "seconds", "ns_per_step"])

with open("errors.csv", "a", newline="") as fe, open("accuracy.csv", "a", newline="") as fa:
    we, wa = csv.writer(fe), csv.writer(fa)
    for lang, bits, vals in runs():
        with gmpy2.context(precision=2048):
            errs = [max(abs(float(v - r)), 1e-320) for v, r in zip(vals, ref)]
        fb = next((n for n in range(STEPS) if errs[n] > 1e-6), -1)
        for n_, e in enumerate(errs):
            we.writerow([lang, bits, n_, "%.6f" % np.log10(e)])
        wa.writerow([lang, bits, fb])
        print(f"{lang} {bits}: first_bad={fb}")

import sys
if "skip_speed" not in sys.argv:
    with open("speed.csv", "a", newline="") as fs:
        ws = csv.writer(fs)
        for row in json.load(open("tmp/speed.json")):
            ws.writerow([row["language"], row["bits"], row["N"],
                         "%.6f" % row["seconds"], "%.3f" % row["ns_per_step"]])
print("CSVs done")
