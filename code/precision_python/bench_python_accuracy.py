"""Python high-precision logistic-map benchmark: reference + accuracy.

Map: x(n+1) = 4*x(n)*(1-x(n)), x(0) = 0.1 created from the STRING "0.1"
at the target precision, steps 0..399.
Reference: gmpy2 (MPFR 4.2.2) at 2048 bits, saved to reference.csv with
60 significant digits. Errors are computed against the in-memory 2048-bit
reference at 2112-bit precision (relative rounding 2^-2112, negligible).
"""
import csv, math, os
import gmpy2, mpmath

STEPS = 400
REF_BITS = 2048
ERR_CTX = 2112          # precision used for the error computation
THRESHOLD = 1e-6

def gmpy2_ctx(bits):
    c = gmpy2.get_context()
    c.precision = bits
    c.round = gmpy2.RoundToNearest   # round to nearest (explicit)
    gmpy2.set_context(c)

# ---------------- reference ----------------
if os.path.exists("reference.csv"):
    with open("reference.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["step", "x"], rows[0]
    ref_str = [r[1] for r in rows[1:]]
    assert len(ref_str) == STEPS, len(ref_str)
    gmpy2_ctx(REF_BITS)
    ref = [gmpy2.mpfr(s) for s in ref_str]
    mpmath.mp.prec = REF_BITS
    ref_m = [mpmath.mpf(s) for s in ref_str]
    print("reference.csv exists: loaded (in-memory refs re-parsed from 60-digit strings)")
else:
    gmpy2_ctx(REF_BITS)
    x = gmpy2.mpfr("0.1")
    ref = []
    for _ in range(STEPS):
        ref.append(x)
        x = 4 * x * (1 - x)
    ref_str = [format(v, ".59e") for v in ref]      # 60 significant digits
    with open("reference.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "x"])
        for i, s in enumerate(ref_str):
            w.writerow([i, s])
    mpmath.mp.prec = REF_BITS
    xm = mpmath.mpf("0.1")
    ref_m = []
    for _ in range(STEPS):
        ref_m.append(xm)
        xm = 4 * xm * (1 - xm)
    mism = sum(1 for a, b in zip(ref, ref_m) if gmpy2.mpq(a) != b)
    print(f"reference.csv created. gmpy2-2048 vs mpmath-2048 mismatches: {mism}/400")
    print("ref[0] =", ref_str[0], " ref[399] =", ref_str[399][:30], "...")

# ---------------- runs (x0 always from the string "0.1") ----------------
def run_float():
    x = float("0.1")
    traj = []
    for _ in range(STEPS):
        traj.append(x)
        x = 4.0 * x * (1.0 - x)
    return traj

def run_gmpy2(bits):
    gmpy2_ctx(bits)
    x = gmpy2.mpfr("0.1")
    traj = []
    for _ in range(STEPS):
        traj.append(x)
        x = 4 * x * (1 - x)
    return traj

def run_mpmath(bits):
    mpmath.mp.prec = bits
    x = mpmath.mpf("0.1")
    traj = []
    for _ in range(STEPS):
        traj.append(x)
        x = 4 * x * (1 - x)
    return traj

traj_f    = run_float()
traj_g128 = run_gmpy2(128)
traj_g256 = run_gmpy2(256)
traj_m128 = run_mpmath(128)
traj_m256 = run_mpmath(256)

same128 = sum(1 for a, b in zip(traj_g128, traj_m128) if gmpy2.mpq(a) != b)
same256 = sum(1 for a, b in zip(traj_g256, traj_m256) if gmpy2.mpq(a) != b)
print(f"gmpy2 vs mpmath mismatches over 400 steps: 128-bit {same128}, 256-bit {same256}")

# ---------------- errors vs the 2048-bit reference ----------------
gmpy2_ctx(ERR_CTX)
mpmath.mp.prec = ERR_CTX

def errs_from(traj, kind):
    out = []
    for i in range(STEPS):
        if kind == "float":
            d = gmpy2.mpfr(traj[i]) - ref[i]
        elif kind == "gmpy2":
            d = traj[i] - ref[i]
        else:
            d = traj[i] - ref_m[i]
        out.append(float(abs(d)) if d != 0 else 0.0)
    return out

def first_bad(errs):
    for i, e in enumerate(errs):
        if e > THRESHOLD:
            return i
    return -1

runs = [("Python-float", 53, traj_f, "float"),
        ("Python-gmpy2", 128, traj_g128, "gmpy2"),
        ("Python-gmpy2", 256, traj_g256, "gmpy2"),
        ("Python-mpmath", 128, traj_m128, "mpmath"),
        ("Python-mpmath", 256, traj_m256, "mpmath")]

err_data, acc_rows, zero_count = [], [], 0
for lang, bits, traj, kind in runs:
    errs = errs_from(traj, kind)
    zeros = sum(1 for e in errs if e == 0.0)
    zero_count += zeros
    fb = first_bad(errs)
    err_data.append((lang, bits, errs))
    acc_rows.append((lang, bits, fb))

print("\nfirst step with |x(n)-ref(n)| > 1e-6  (C++ expectation in parentheses):")
exp = {("Python-float", 53): 36, ("Python-gmpy2", 128): 115,
       ("Python-gmpy2", 256): 242, ("Python-mpmath", 128): 115,
       ("Python-mpmath", 256): 242}
for lang, bits, fb in acc_rows:
    print(f"  {lang:<14} {bits:>3} bits: {fb:>4}  (expected {exp[(lang, bits)]})")
print("exact-zero errors encountered:", zero_count)

by_key = {(l, b): e for l, b, e in err_data}
keys = [("Python-float", 53), ("Python-gmpy2", 128), ("Python-gmpy2", 256),
        ("Python-mpmath", 128), ("Python-mpmath", 256)]
print("\nlog10|err| at selected steps:")
print("step | " + " | ".join(f"{l.replace('Python-','')}{b}" for l, b in keys))
for n in (0, 35, 36, 37, 114, 115, 116, 241, 242, 243, 399):
    row = []
    for l, b in keys:
        e = by_key[(l, b)][n]
        row.append(f"{math.log10(e):8.2f}" if e > 0 else "     -  ")
    print(f"{n:>4} | " + " | ".join(row))

# ---------------- write CSVs (append if present, else create with header) ----------------
def write_csv(path, header, rows):
    exist = os.path.exists(path)
    with open(path, "a" if exist else "w", newline="") as f:
        w = csv.writer(f)
        if not exist:
            w.writerow(header)
        w.writerows(rows)
    return exist

err_rows = []
for lang, bits, errs in err_data:
    for n, e in enumerate(errs):
        err_rows.append((lang, bits, n, math.log10(e) if e > 0 else -999))
ex1 = write_csv("errors.csv", ["language", "bits", "step", "log10_abs_err"], err_rows)
ex2 = write_csv("accuracy.csv", ["language", "bits", "first_bad_step"], acc_rows)
print(f"\nerrors.csv: {'appended' if ex1 else 'created'}, {len(err_rows)} rows")
print(f"accuracy.csv: {'appended' if ex2 else 'created'}, {len(acc_rows)} rows")

# ---------------- cross-language comparison at step 200 ----------------
with open("errors.csv") as f:
    allrows = list(csv.reader(f))[1:]
g256_200 = None
others = {}
for lang, bits, step, lg in allrows:
    if int(step) != 200:
        continue
    if lang == "Python-gmpy2" and bits == "256":
        g256_200 = float(lg)
    elif not lang.startswith("Python"):
        others[(lang, bits)] = float(lg)
print("\nCross-check at step 200 (gmpy2 256-bit):", 
      f"log10|err| = {g256_200:.3f}" if g256_200 is not None else "n/a")
if others:
    for (lang, bits), lg in sorted(others.items()):
        absdiff = abs(10**lg - 10**g256_200)
        print(f"  vs {lang} {bits}b (log10={lg:.3f}): |abs_err diff| = {absdiff:.3e}")
    lgmax = max(others.values(), key=lambda v: abs(v - (g256_200 or 0)))
    print(f"  largest log10 difference: {abs(lgmax - g256_200):.3f}")
else:
    print("  no other languages present in errors.csv -> cross-language check N/A")
