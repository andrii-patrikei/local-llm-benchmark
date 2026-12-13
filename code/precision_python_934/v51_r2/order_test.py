
import gmpy2

def run(bits, order):
    ctx = gmpy2.get_context(); ctx.precision = bits; ctx.round = gmpy2.RoundToNearest
    ctx2 = gmpy2.get_context(); ctx2.precision = 2048
    ref = []; x = gmpy2.mpfr("0.1", precision=2048); four = gmpy2.mpfr(4)
    for n in range(400):
        ref.append(x); x = four * x * (1 - x)
    x = gmpy2.mpfr("0.1", precision=bits); four = gmpy2.mpfr(4)
    ctx.precision = bits
    first_bad = None
    for n in range(400):
        if order == "a":   x_new = four * x * (1 - x)      # (4x)(1-x)
        elif order == "b": x_new = four * (x * (1 - x))    # 4(x(1-x))
        elif order == "c": x_new = x * four * (1 - x)      # same as a numerically? test
        elif order == "d": x_new = four * x - (four * x) * x  # 4x - 4x^2
        if abs(x_new - ref[n+1]) > gmpy2.mpfr("0.000001") if n+1 < 400 else False:
            pass
        x = x_new
    # recompute first bad properly
    ctx.precision = bits
    x = gmpy2.mpfr("0.1", precision=bits); four = gmpy2.mpfr(4)
    for n in range(400):
        if abs(x - ref[n]) > gmpy2.mpfr("0.000001"):
            return n
        if order == "a":   x = four * x * (1 - x)
        elif order == "b": x = four * (x * (1 - x))
        elif order == "c": x = x * four * (1 - x)
        elif order == "d": x = four * x - (four * x) * x
    return -1

for bits in (128, 256):
    for order in "abcd":
        print(bits, order, run(bits, order))
