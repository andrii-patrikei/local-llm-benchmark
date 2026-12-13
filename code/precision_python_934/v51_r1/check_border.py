import gmpy2, mpmath, math

STEPS = 400
gmpy2.set_context(gmpy2.context(precision=2048))

# reference (same as before)
def run_gmpy2(bits):
    gmpy2.set_context(gmpy2.context(precision=bits))
    x = gmpy2.mpfr("0.1", bits)
    vals = [x]
    for _ in range(STEPS - 1):
        x = 4 * x * (1 - x)
        vals.append(x)
    gmpy2.set_context(gmpy2.context(precision=2048))
    return vals

ref = run_gmpy2(2048)

# 256-bit run, print errors around steps 238..244
gmpy2.set_context(gmpy2.context(precision=256))
x = gmpy2.mpfr("0.1", 256)
vals = [x]
for _ in range(STEPS - 1):
    x = 4 * x * (1 - x)
    vals.append(x)
gmpy2.set_context(gmpy2.context(precision=2048))

for n in range(236, 246):
    e = abs(vals[n] - ref[n])
    print(f"step {n}: |err| = {float(e):.6e}  log10 = {math.log10(float(e)):.4f}  bad={float(e) > 1e-6}")

# also check the mpmath 256 run
mpmath.mp.prec = 256
y = mpmath.mpf("0.1")
mvals = [y]
for _ in range(STEPS - 1):
    y = 4 * y * (1 - y)
    mvals.append(y)
print("\nmpmath 256 near threshold:")
for n in range(238, 244):
    e = abs(mpmath.nstr(mvals[n], 100, strip_zeros=False) and gmpy2.mpfr(mpmath.nstr(mvals[n], 100, strip_zeros=False), 2048) - ref[n])
    print(f"step {n}: |err| = {float(e):.6e}  bad={float(e) > 1e-6}")
