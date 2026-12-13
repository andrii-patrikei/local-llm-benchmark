
import gmpy2
ctx = gmpy2.get_context(); ctx.precision = 2048; ctx.round = gmpy2.RoundToNearest
ref = []; x = gmpy2.mpfr("0.1", precision=2048); four = gmpy2.mpfr(4)
for n in range(400):
    ref.append(x); x = four * x * (1 - x)
TH = gmpy2.mpfr("0.000001")

def run(bits, order):
    ctx = gmpy2.get_context(); ctx.precision = bits; ctx.round = gmpy2.RoundToNearest
    four = gmpy2.mpfr(4)
    x = gmpy2.mpfr("0.1", precision=bits)
    for n in range(400):
        if abs(x - ref[n]) > TH:
            return n
        if order == "e":   x = x * (four - four * x)
        elif order == "f": x = four * (x - x * x)
        elif order == "g": x = four * x - four * x * x
        elif order == "h":  # fma style: 4x - 4x^2 via fma
            x = ctx.fma(four, x, -(four * x) * x) if hasattr(ctx, "fma") else four*x*(1-x)
    return -1

for bits in (128, 256):
    for order in "efgh":
        print(bits, order, run(bits, order))
