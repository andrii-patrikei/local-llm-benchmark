import gmpy2, mpmath
from fractions import Fraction

# independent reference: mpmath @ 2048 bits
mpmath.mp.prec = 2048
y = mpmath.mpf("0.1")
mvals = [y]
for _ in range(399):
    y = 4 * y * (1 - y)
    mvals.append(y)

# gmpy2 reference from reference.csv (60 digits) + recompute in memory
gmpy2.set_context(gmpy2.context(precision=2048))
x = gmpy2.mpfr("0.1", 2048)
gvals = [x]
for _ in range(399):
    x = 4 * x * (1 - x)
    gvals.append(x)

# compare first, middle, last steps
for n in [0, 1, 2, 100, 200, 399]:
    d = abs(gmpy2.mpfr(mpmath.nstr(mvals[n], 100, strip_zeros=False), 2048) - gvals[n])
    print(f"step {n}: gmpy2 vs mpmath diff = {float(d):.3e}")

# exact rational check for first 3 steps
r = Fraction(1, 10)
for _ in range(3):
    r = 4 * r * (1 - r)
print("exact rational steps 1..3:", [str(Fraction(4*f*(1-f))) if False else None for f in []] or "")
r = Fraction(1, 10)
vals = [r]
for _ in range(3):
    r = 4 * r * (1 - r)
    vals.append(r)
print("exact:", [float(v) for v in vals])
print("ref.csv step1..3:", [float(open("reference.csv").readlines()[i+1].split(",")[1]) for i in range(1,4)])
