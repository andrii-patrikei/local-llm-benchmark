import gmpy2
ctx = gmpy2.get_context()

def reference(bits):
    ctx.precision = bits; ctx.round = gmpy2.RoundToNearest
    x = gmpy2.mpfr("0.1"); out = []
    for n in range(400):
        out.append(x); x = 4*x*(1-x)
    return out

def first_bad(bits, ref, variant="std", x0_from_double=False):
    ctx.precision = bits; ctx.round = gmpy2.RoundToNearest
    x = gmpy2.mpfr(0.1) if x0_from_double else gmpy2.mpfr("0.1")
    for n in range(400):
        e = abs(x - ref[n])
        if e > 1e-6: return n
        if variant == "std":    x = 4*x*(1-x)
        elif variant == "poly": x = 4*x - 4*x*x
        elif variant == "rhs":  x = x*(4*(1-x))
    return None

ref2048 = reference(2048)
print("std, ref2048, x0 string      :", first_bad(256, ref2048))
print("std, ref1024                 :", first_bad(256, reference(1024)))
print("std, ref4096                 :", first_bad(256, reference(4096)))
print("poly 4x-4x^2, ref2048        :", first_bad(256, ref2048, "poly"))
print("rhs x*(4*(1-x)), ref2048     :", first_bad(256, ref2048, "rhs"))
print("x0 from double 0.1, ref2048  :", first_bad(256, ref2048, x0_from_double=True))
print("128-bit std (sanity, expect 115):", first_bad(128, ref2048))
# also: threshold >= instead of >
ctx.precision = 256
x = gmpy2.mpfr("0.1")
for n in range(400):
    e = abs(x - ref2048[n])
    if e >= 1e-6:
        print("first step with >= 1e-6:", n); break
    x = 4*x*(1-x)
