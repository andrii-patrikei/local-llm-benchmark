
import gmpy2, mpmath
x = gmpy2.mpfr("0.1")
print("mpfr format 60:", x.format(60))
ctx = gmpy2.get_context()
ctx.prec = 128
y = gmpy2.mpfr("0.1")
print("prec128 step:", gmpy2.mpfr(4)*y*(1-y))
mpmath.mp.prec = 128
z = mpmath.mpf("0.1")
print("mpmath:", z*(1-z)*4)
print("float:", 4*0.1*(1-0.1))
