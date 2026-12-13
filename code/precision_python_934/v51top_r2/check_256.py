import gmpy2, mpmath

STEPS = 400
ref_str = []
with open("reference.csv") as f:
    r = csv = __import__("csv").reader(f); next(r)
    for row in r:
        ref_str.append(row[1])

ctx = gmpy2.get_context()
old = ctx.precision
ctx.precision = 2048
ref = [gmpy2.mpfr(s) for s in ref_str]
thresh = gmpy2.mpfr("1e-6")

def traj_gmpy2(bits):
    c = gmpy2.get_context(); c.precision = bits; c.round = gmpy2.RoundToNearest
    x = gmpy2.mpfr("0.1", precision=bits)
    t = []
    for n in range(STEPS):
        t.append(x); x = 4*x*(1-x)
    c.precision = old
    return t

def traj_mpmath(bits):
    oldp = mpmath.mp.prec
    mpmath.mp.prec = bits
    x = mpmath.mpf("0.1")
    t = []
    for n in range(STEPS):
        t.append(x); x = 4*x*(1-x)
    mpmath.mp.prec = oldp
    return t

# 1) errors around the 256-bit crossover, with full detail
t256 = traj_gmpy2(256)
print("256-bit errors near crossover (reference = 60-digit stored 2048-bit run):")
for n in range(238, 245):
    e = abs(t256[n] - ref[n])
    print(f"  step {n}: |err| = {format(e, '.6e')}   > 1e-6 ? {e > thresh}")

# also vs a FULL-precision (unscaled-string) 2048-bit reference: recompute ref in memory
c = gmpy2.get_context(); c.precision = 2048
x = gmpy2.mpfr("0.1", precision=2048)
ref_full = []
for n in range(STEPS):
    ref_full.append(x); x = 4*x*(1-x)
c.precision = old
print("256-bit errors vs full-precision reference (steps 240-242):")
for n in range(240, 243):
    e = abs(t256[n] - ref_full[n])
    print(f"  step {n}: |err| = {format(e, '.6e')}   > 1e-6 ? {e > thresh}")

# 2) proper bit-level cross-check gmpy2 vs mpmath:
#    256-bit values have <=78 exact decimal digits; round gmpy2 value to 100 digits
#    and compare NUMERICALLY with the mpmath value (not string-formatted).
for bits in (128, 256):
    tg = traj_gmpy2(bits)
    tm = traj_mpmath(bits)
    oldp = mpmath.mp.prec
    mpmath.mp.prec = 2048
    same = 0
    for n in range(STEPS):
        if mpmath.mpf(format(tg[n], ".99e")) == tm[n]:
            same += 1
    mpmath.mp.prec = oldp
    print(f"cross-check {bits} bits: gmpy2 == mpmath at {same}/{STEPS} steps (numeric, 100-digit)")
