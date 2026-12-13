"""Accuracy: 400 steps, first step where |x(n)-ref(n)| > 1e-6.
Runs: float(53), gmpy2(128,256), mpmath(128,256). x0 from string '0.1' at target precision."""
import gmpy2, mpmath, csv, math, os

STEPS = 400
SENTINEL = -999.0   # errors.csv value when the error is exactly 0 (log10 undefined)
old_mp_prec = mpmath.mp.prec

# ---- load reference (60 digits ~ 199 bits, parsed exactly at 2048 bits) ----
ref_str = []
with open("reference.csv") as f:
    r = csv.reader(f); next(r)
    for row in r:
        ref_str.append(row[1])

ctx = gmpy2.get_context()
old_prec = ctx.precision
ctx.precision = 2048
ctx.round = gmpy2.RoundToNearest
ref_mpf = [gmpy2.mpfr(s) for s in ref_str]
ref_float = [float(s) for s in ref_str]
thresh_g = gmpy2.mpfr("1e-6")
thresh_m = mpmath.mpf("1e-6")

def log10_of(e):
    return SENTINEL if e == 0 else math.log10(float(e))

out = {}

# ---- Python float (53 bits); float("0.1") = string parsed at 53 bits ----
x = float("0.1")
errs = []
for n in range(STEPS):
    errs.append(abs(x - ref_float[n]))
    x = 4.0 * x * (1.0 - x)
out[("Python-float", 53)] = dict(
    errs_log10=[log10_of(e) for e in errs],
    first_bad=next((n for n in range(STEPS) if errs[n] > 1e-6), None),
    err200=log10_of(errs[200]), x200=None)

# ---- gmpy2 ----
def run_gmpy2(bits):
    c = gmpy2.get_context()
    c.precision = bits
    c.round = gmpy2.RoundToNearest
    x = gmpy2.mpfr("0.1", precision=bits)   # string -> target precision, round-to-nearest
    traj = []
    for n in range(STEPS):
        traj.append(x)
        x = 4 * x * (1 - x)
    c.precision = 2048                      # error computed at 2048 bits (exact)
    errs = [abs(traj[n] - ref_mpf[n]) for n in range(STEPS)]
    fb = next((n for n in range(STEPS) if errs[n] > thresh_g), None)
    x200 = format(traj[200], ".59e")
    c.precision = old_prec
    return [log10_of(e) for e in errs], fb, log10_of(errs[200]), x200, traj

gmpy2_trajs = {}
for bits in (128, 256):
    lg, fb, e200, x200, traj = run_gmpy2(bits)
    out[("Python-gmpy2", bits)] = dict(errs_log10=lg, first_bad=fb, err200=e200, x200=x200)
    gmpy2_trajs[bits] = traj

# ---- mpmath ----
def run_mpmath(bits):
    mpmath.mp.prec = bits
    x = mpmath.mpf("0.1")                   # string -> target precision, round-to-nearest
    traj = []
    for n in range(STEPS):
        traj.append(x)
        x = 4 * x * (1 - x)
    mpmath.mp.prec = 2048
    errs = [abs(traj[n] - mpmath.mpf(ref_str[n])) for n in range(STEPS)]
    fb = next((n for n in range(STEPS) if errs[n] > thresh_m), None)
    mpmath.mp.prec = old_mp_prec
    return [log10_of(e) for e in errs], fb, log10_of(errs[200]), traj

mpmath_trajs = {}
for bits in (128, 256):
    lg, fb, e200, traj = run_mpmath(bits)
    out[("Python-mpmath", bits)] = dict(errs_log10=lg, first_bad=fb, err200=e200, x200=None)
    mpmath_trajs[bits] = traj

# ---- cross-check gmpy2 vs mpmath trajectories (bit-level, via 60-digit strings) ----
for bits in (128, 256):
    same = sum(1 for n in range(STEPS)
               if format(gmpy2_trajs[bits][n], ".59e") == mpmath.nstr(mpmath_trajs[bits][n], 60))
    print(f"cross-check {bits} bits: gmpy2 vs mpmath identical at {same}/{STEPS} steps")

# ---- append errors.csv ----
new_file = not os.path.exists("errors.csv")
with open("errors.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new_file:
        w.writerow(["language", "bits", "step", "log10_abs_err"])
    for (lang, bits), d in out.items():
        for n, lg in enumerate(d["errs_log10"]):
            w.writerow([lang, bits, n, f"{lg:.6f}"])

# ---- append accuracy.csv ----
new_file = not os.path.exists("accuracy.csv")
with open("accuracy.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new_file:
        w.writerow(["language", "bits", "first_bad_step"])
    for (lang, bits), d in out.items():
        w.writerow([lang, bits, d["first_bad"]])

# ---- report ----
print("\nfirst step with |x-ref| > 1e-6  (expected from C++ run: double 36, 128-bit 115, 256-bit 242):")
for (lang, bits), d in out.items():
    print(f"  {lang:15s} {bits:3d} bits -> first_bad_step = {d['first_bad']}   log10|err|(200) = {d['err200']:.3f}")
print("\ngmpy2 256-bit x(200) =", out[("Python-gmpy2", 256)]["x200"])

# ---- other languages already in errors.csv: compare with gmpy2-256 at step 200 ----
others = []
with open("errors.csv") as f:
    for row in csv.DictReader(f):
        if not row["language"].startswith("Python") and int(row["step"]) == 200:
            others.append(row)
if others:
    lg_g256 = out[("Python-gmpy2", 256)]["err200"]
    diffs = [(row["language"], row["bits"], abs(lg_g256 - float(row["log10_abs_err"]))) for row in others]
    print("step-200 |log10err| differences vs gmpy2-256:", diffs)
    print("largest difference:", max(diffs, key=lambda t: t[2]))
else:
    print("errors.csv contained no pre-existing rows from other languages -> no step-200 comparison possible.")
