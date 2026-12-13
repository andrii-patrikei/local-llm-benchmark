import gmpy2, mpmath
gmpy2.set_context(gmpy2.context(precision=2048))

# mpf -> mpfr via nstr (100 digits)
mpmath.mp.prec = 128
z = mpmath.mpf("0.1")
s100 = mpmath.nstr(z, 100, strip_zeros=False)
conv = gmpy2.mpfr(s100, 2048)
ref2048 = gmpy2.mpfr("0.1", 2048)
print("nstr-conv abs err vs ref:", abs(conv - ref2048))

# exact man/exp method
man, exp = z.man, z.exp
m = gmpy2.mpfr(man, 2048)
scaled = m * gmpy2.mpfr(2) ** exp if exp >= 0 else m / gmpy2.mpfr(2) ** (-exp)
print("man/exp abs err vs ref:", abs(scaled - ref2048))
print("man bits:", man.bit_length(), "exp:", exp)

# reference.csv formatting: 60 significant digits
print("format 60 sig digits:", f"{ref2048:.59e}")

# mpmath mpf .man/.exp attributes exist?
print("mpf attrs ok:", hasattr(z, 'man'), hasattr(z, 'exp'))

# check gmpy2 module-level funcs available
print("has sqrt?", hasattr(gmpy2, 'sqrt'), "has log?", hasattr(gmpy2, 'log'), "has abs?", hasattr(gmpy2, 'abs'))
