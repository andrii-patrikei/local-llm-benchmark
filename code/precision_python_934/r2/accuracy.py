import csv, os, math
import gmpy2, mpmath

# ---------- self-test of first_bad_step on a tiny hand-made example ----------
def first_bad(xs, ref, thresh=1e-6):
    for i, (x, r) in enumerate(zip(xs, ref)):
        if abs(x - r) > thresh:
            return i
    return -1

assert first_bad([1.0, 2.0, 3.5], [1.0, 2.0, 3.0]) == 2      # deviates at index 2
assert first_bad([0.0, 1e-6], [0.0, 0.0]) == -1              # strictly > threshold
assert first_bad([0.0, 1.000001], [0.0, 0.0]) == 1
print("self-test first_bad OK")

STEPS = 399

def logistic_gmpy2(bits, steps):
    with gmpy2.context(precision=bits, round=gmpy2.RoundToNearest):
        x = gmpy2.mpfr('0.1', precision=bits)   # from STRING '0.1' at target precision
        out = []
        for n in range(steps + 1):
            if n: x = 4 * x * (1 - x)
            out.append(x)
    return out

def logistic_mpmath(bits, steps):
    old = mpmath.mp.prec
    mpmath.mp.prec = bits
    x = mpmath.mpf('0.1')                       # from STRING '0.1' at target precision
    out = []
    for n in range(steps + 1):
        if n: x = 4 * x * (1 - x)
        out.append(x)
    mpmath.mp.prec = old
    return out

def logistic_float(steps):
    x = float('0.1')                            # nearest double of the string '0.1'
    out = []
    for n in range(steps + 1):
        if n: x = 4.0 * x * (1.0 - x)
        out.append(x)
    return out

# ---------- reference ----------
if os.path.exists('reference.csv'):
    print("reference.csv exists -> using it")
    with open('reference.csv') as f:
        r = csv.reader(f); next(r)
        ref_str = [row[1] for row in r]
    assert len(ref_str) == STEPS + 1
else:
    with gmpy2.context(precision=2048, round=gmpy2.RoundToNearest):
        x = gmpy2.mpfr('0.1')
        ref = [x]
        for n in range(STEPS):
            x = 4 * x * (1 - x)
            ref.append(x)
    ref_str = [format(v, '.60g') for v in ref]   # 60 significant digits (trailing zeros stripped)
    with open('reference.csv', 'w') as f:
        f.write("step,x\n")
        for n, s in enumerate(ref_str):
            f.write(f"{n},{s}\n")
    print("reference.csv created (2048-bit gmpy2, 60 significant digits)")

# ---------- verify reference.csv holds 60 significant digits ----------
# independent check: recompute 2048-bit reference in memory, compare to CSV values
with gmpy2.context(precision=2048, round=gmpy2.RoundToNearest):
    x = gmpy2.mpfr('0.1')
    ref2048 = [x]
    for n in range(STEPS):
        x = 4 * x * (1 - x)
        ref2048.append(x)
with gmpy2.context(precision=2100, round=gmpy2.RoundToNearest):
    maxdev = max(abs(gmpy2.mpfr(s) - v) for s, v in zip(ref_str, ref2048))
print(f"reference.csv check: max |csv_value - 2048-bit reference| = {float(maxdev):.3e} (must be <= 5e-61 for 60 digits)")

# ---------- accuracy runs ----------
runs = [
    ("Python-float",  53,  logistic_float(STEPS)),
    ("Python-gmpy2",  128, logistic_gmpy2(128, STEPS)),
    ("Python-gmpy2",  256, logistic_gmpy2(256, STEPS)),
    ("Python-mpmath", 128, logistic_mpmath(128, STEPS)),
    ("Python-mpmath", 256, logistic_mpmath(256, STEPS)),
]

# errors + first bad step, all arithmetic on the error done at 2100 bits
err_rows, acc_rows, errs_by_run = [], [], {}
with gmpy2.context(precision=2100, round=gmpy2.RoundToNearest):
    ref_mpfr = [gmpy2.mpfr(s) for s in ref_str]
    for lang, bits, xs in runs:
        errs = []
        fb = -1
        for n in range(STEPS + 1):
            if lang == "Python-mpmath":
                v = gmpy2.mpfr(mpmath.nstr(xs[n], 80))   # 80 digits >> needed
            else:
                v = gmpy2.mpfr(xs[n])                    # mpfr/float convert exactly at 2100 bits
            e = float(abs(v - ref_mpfr[n]))
            errs.append(e)
            if fb < 0 and e > 1e-6:
                fb = n
            log10e = math.log10(max(e, 1e-100))          # clip (no exact zeros expected)
            err_rows.append([lang, bits, n, f"{log10e:.6f}"])
        errs_by_run[(lang, bits)] = errs
        acc_rows.append([lang, bits, fb])
        print(f"{lang} bits={bits}: first_bad_step = {fb}")

# error at step 200 for every config (low vs high precision, side by side)
for (lang, bits), errs in errs_by_run.items():
    print(f"  |err| at step 200: {lang}/{bits}: {errs[200]:.3e}")

# boundary inspection around the 256-bit crossing (expected 242 from C++, we saw 241)
for (lang, bits) in [("Python-gmpy2", 256), ("Python-mpmath", 256)]:
    errs = errs_by_run[(lang, bits)]
    line = "  ".join(f"{n}:{errs[n]:.2e}" for n in range(238, 246))
    print(f"boundary {lang}/256 steps 238-245 -> {line}")

# cross-check: gmpy2-256 vs mpmath-256 at step 200 (independent implementations)
with gmpy2.context(precision=2100, round=gmpy2.RoundToNearest):
    a = gmpy2.mpfr(errs_by_run and runs[2][2][200])
    b = gmpy2.mpfr(mpmath.nstr(runs[4][2][200], 100))    # 100 digits round-trips 256 bits (~77 digits)
    d = abs(a - b)
print(f"cross-check step 200: gmpy2-256 vs mpmath-256 |diff| = {float(d):.3e}, bit-identical = {a == b}")

# ---------- write CSVs (upsert by key -> idempotent reruns) ----------
def upsert(path, header, keycols, rows):
    existing = []
    if os.path.exists(path):
        with open(path) as f:
            existing = list(csv.reader(f))[1:]
    idx = [header.index(c) for c in keycols]
    newkeys = {tuple(str(r[i]) for i in idx) for r in rows}
    existing = [row for row in existing if tuple(str(row[i]) for i in idx) not in newkeys]
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(existing); w.writerows(rows)

upsert('errors.csv', ['language','bits','step','log10_abs_err'], ['language','bits','step'], err_rows)
upsert('accuracy.csv', ['language','bits','first_bad_step'], ['language','bits'], acc_rows)
print("errors.csv / accuracy.csv written")
