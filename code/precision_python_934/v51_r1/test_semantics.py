import gmpy2, mpmath

# --- how many digits does gmpy2 mpfr str print? ---
x64 = gmpy2.mpfr("0.1", 64)
s = str(x64)
print("str(mpfr 0.1 @64):", s, "len:", len(s))

# --- do binary ops use context precision or operand precision? ---
gmpy2.set_context(gmpy2.context(prec=2048))
x = gmpy2.mpfr("0.1", 128)
y = x / 3
print("x(128-bit)/3 with ctx 2048 -> str len:", len(str(y)))
gmpy2.set_context(gmpy2.context(prec=128))
y2 = x / 3
print("x(128-bit)/3 with ctx 128  -> str len:", len(str(y2)))

# --- rounding mode check: is it round-to-nearest? ---
gmpy2.set_context(gmpy2.context(prec=64))
a = gmpy2.mpfr("1", 64) / 3
print("1/3 @64:", str(a)[:40])
print("mpfr get_round_mode:", gmpy2.get_context().round_mode if hasattr(gmpy2.get_context(), 'round_mode') else 'n/a')

# --- mpmath: mpf -> mpfr exact-ish conversion via nstr ---
mpmath.mp.prec = 128
z = mpmath.mpf("0.1")
s100 = mpmath.nstr(z, 100, strip_zeros=False)
print("nstr(z,100):", s100[:60], "...")
conv = gmpy2.mpfr(s100, 2048)
print("conv - mpfr('0.1',2048):", gmpy2.abs(conv - gmpy2.mpfr("0.1", 2048)))

# --- exact man/exp conversion ---
man, exp = z.man, z.exp
m = gmpy2.mpfr(man, 2048)
# scale by 2^exp exactly: multiply by powers of two is exact if enough precision
scaled = m * gmpy2.mpfr(2) ** exp if exp >= 0 else m / gmpy2.mpfr(2) ** (-exp)
print("man/exp method bits(man):", man.bit_length(), "exp:", exp)
