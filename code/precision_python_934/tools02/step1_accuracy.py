
"""Step 1: reference (gmpy2 2048-bit) + accuracy runs (float, gmpy2 128/256, mpmath 128/256).
Errors are computed against the saved reference.csv (60 significant digits), parsed at 512 bits."""
import csv, math, gmpy2, mpmath

STEPS = 400
THRESH = 1e-6
ctx = gmpy2.get_context()

def first_bad(errs, thresh=THRESH):
    """First index with errs[i] > thresh, else -1. argmin-style: first minimum rule not needed."""
    for i, e in enumerate(errs):
        if e > thresh:
            return i
    return -1

# ---- self-tests on tiny hand-made examples ----
assert first_bad([0.0, 2e-7, 5e-7, 2e-6, 1e-5]) == 3   # hand-computed: index 3
assert first_bad([0.0]*5) == -1
# hand-computed map steps: x0=0.5 -> x1=4*0.5*0.5=1.0 -> x2=0.0, at 128 bits, both libs
ctx.precision = 128
v = gmpy2.mpfr("0.5")
four, one = gmpy2.mpfr(4), gmpy2.mpfr(1)
v = four * v * (one - v); assert v == gmpy2.mpfr(1), v
v = four * v * (one - v); assert v == 0, v
mp = mpmath.mp; mp.prec = 128
w = mp.mpf("0.5")
w = mp.mpf(4) * w * (mp.mpf(1) - w); assert w == 1, w
w = mp.mpf(4) * w * (mp.mpf(1) - w); assert w == 0, w
print("self-tests OK (first_bad scan + map steps x0=0.5 -> 1.0 -> 0.0)")

# ---- reference: gmpy2 at 2048 bits ----
def gmpy2_traj(p, nsteps):
    ctx.precision = p
    x = gmpy2.mpfr("0.1")            # precision 0 -> current context precision (per help(gmpy2.mpfr))
    four, one = gmpy2.mpfr(4), gmpy2.mpfr(1)
    traj = [x]
    for _ in range(nsteps):
        x = four * x * (one - x)
        traj.append(x)
    return traj

ref = gmpy2_traj(2048, STEPS)
with open("reference.csv", "w", newline="") as f:
    wtr = csv.writer(f)
    wtr.writerow(["step", "x"])
    for i, v in enumerate(ref):
        wtr.writerow([i, format(v, ".59e")])   # 60 significant digits
print("reference.csv written (400 steps, 2048-bit gmpy2, 60 sig digits)")

# independent check: closed form x_n = sin^2(2^n * arcsin(sqrt(x0))) via mpmath, n=1..12
mp.prec = 600
theta = mpmath.asin(mpmath.sqrt(mp.mpf("0.1")))  # arcsin(sqrt(0.1))
maxdiff = 0
for n in range(1, 13):
    cf = mpmath.sin(theta * 2**n)**2
    d = abs(cf - mpmath.mpf(format(ref[n], ".300e")))
    maxdiff = max(maxdiff, float(d))
print("closed-form check n=1..12 vs 2048-bit reference: max diff = %.3e" % maxdiff)

# ---- accuracy runs ----
def run_float():
    x = float("0.1")
    traj = [x]
    for _ in range(STEPS):
        x = 4.0 * x * (1.0 - x)
        traj.append(x)
    return traj

def run_gmpy2(p):
    return gmpy2_traj(p, STEPS)

def run_mpmath(p):
    mp.prec = p
    x = mp.mpf("0.1")               # string -> correctly rounded at mp.prec
    four, one = mp.mpf(4), mp.mpf(1)
    traj = [x]
    for _ in range(STEPS):
        x = four * x * (one - x)
        traj.append(x)
    return traj

runs = [
    ("Python-float", 53, run_float()),
    ("Python-gmpy2", 128, run_gmpy2(128)),
    ("Python-gmpy2", 256, run_gmpy2(256)),
    ("Python-mpmath", 128, run_mpmath(128)),
    ("Python-mpmath", 256, run_mpmath(256)),
]

# cross-check gmpy2 vs mpmath at equal precision (second independent implementation)
ctx.precision = 512
def mpf_to_mpfr(m):
    return gmpy2.mpfr(mp.nstr(m, 100))   # <=1e-100 relative error, negligible vs 1e-60 test bound
for p in (128, 256):
    g, m = run_gmpy2(p), run_mpmath(p)
    dmax = max(abs(g[i] - mpf_to_mpfr(m[i])) for i in range(STEPS + 1))
    print("gmpy2 vs mpmath at %d bits: max trajectory diff = %.3e (%s)" %
          (p, float(dmax), "identical" if float(dmax) < 1e-60 else "DIFFERENT"))

# ---- errors vs reference.csv (parsed at 512 bits) ----
ctx.precision = 512
refvals = []
with open("reference.csv") as f:
    r = csv.DictReader(f)
    for row in r:
        refvals.append(gmpy2.mpfr(row["x"]))

err_rows = []    # language, bits, step, log10_abs_err
acc_rows = []
for lang, bits, traj in runs:
    errs = []
    for i, xv in enumerate(traj):
        if isinstance(xv, float):
            xv512 = gmpy2.mpfr(xv)          # exact
        elif isinstance(xv, gmpy2.mpfr):
            xv512 = xv                      # exact at 512-bit ctx (128/256-bit values)
        else:
            xv512 = mpf_to_mpfr(xv)
        e = abs(gmpy2.sub(refvals[i], xv512))
        errs.append(e)
    # first bad step
    fb = -1
    for i, e in enumerate(errs):
        if float(e) > THRESH:
            fb = i
            break
    acc_rows.append([lang, bits, fb])
    for i, e in enumerate(errs):
        if e > 0:   # step 0 has exactly zero error -> omitted (log10 undefined)
            err_rows.append([lang, bits, i, "%.10g" % math.log10(float(e))])
    print("%-14s bits=%3d  first_bad_step=%d" % (lang, bits, fb))

with open("errors.csv", "w", newline="") as f:
    wtr = csv.writer(f)
    wtr.writerow(["language", "bits", "step", "log10_abs_err"])
    wtr.writerows(err_rows)
with open("accuracy.csv", "w", newline="") as f:
    wtr = csv.writer(f)
    wtr.writerow(["language", "bits", "first_bad_step"])
    wtr.writerows(acc_rows)
print("errors.csv (%d rows) and accuracy.csv (%d rows) written" % (len(err_rows), len(acc_rows)))

# cross-language comparison at step 200 (if other languages are present in errors.csv)
with open("errors.csv") as f:
    rows = list(csv.DictReader(f))
others = [r for r in rows if r["step"] == "200" and not r["language"].startswith("Python-")]
g256 = [r for r in rows if r["language"] == "Python-gmpy2" and r["bits"] == "256" and r["step"] == "200"]
if others and g256:
    base = float(g256[0]["log10_abs_err"])
    diffs = [(r["language"], r["bits"], abs(float(r["log10_abs_err"]) - base)) for r in others]
    worst = max(diffs, key=lambda t: t[2])
    print("step-200 comparison vs Python-gmpy2/256 (log10 err %.4f): largest diff = %s/%s -> %.4f" %
          (base, worst[0], worst[1], worst[2]))
else:
    print("No other languages in errors.csv -> step-200 comparison not applicable (Python rows only).")
