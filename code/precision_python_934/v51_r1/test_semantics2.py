import gmpy2, mpmath
print([a for a in dir(gmpy2) if 'prec' in a.lower() or 'context' in a.lower()])

# context with keyword
try:
    c = gmpy2.context(precision=2048); print("context(precision=2048) ok, prec =", c.precision)
except Exception as e:
    print("context kwarg fail:", e)

gmpy2.set_context(gmpy2.context(precision=2048))
x = gmpy2.mpfr("0.1", 128)
print("x.precision =", x.precision)
y = x / 3
print("x(128)/3 with ctx 2048 -> y.precision =", y.precision)
gmpy2.set_context(gmpy2.context(precision=128))
y2 = x / 3
print("x(128)/3 with ctx 128  -> y2.precision =", y2.precision)

# rounding mode default
ctx = gmpy2.get_context()
print("round mode:", ctx.round, "precision:", ctx.precision)

# mpf -> mpfr via nstr
mpmath.mp.prec = 128
z = mpmath.mpf("0.1")
s100 = mpmath.nstr(z, 100, strip_zeros=False)
conv = gmpy2.mpfr(s100, 2048)
ref2048 = gmpy2.mpfr("0.1", 2048)
gmpy2.set_context(gmpy2.context(precision=2048))
print("nstr-conv error vs ref:", gmpy2.abs(conv - ref2048))
# exact man/exp method
man, exp = z.man, z.exp
m = gmpy2.mpfr(man, 2048)
if exp >= 0:
    scaled = m * gmpy2.mpfr(2) ** exp
else:
    scaled = m / gmpy2.mpfr(2) ** (-exp)
print("man/exp method error vs ref:", gmpy2.abs(scaled - ref2048))
print("man bits:", man.bit_length(), "exp:", exp)
