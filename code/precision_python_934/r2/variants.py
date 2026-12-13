import csv, gmpy2, mpmath

with open('reference.csv') as f:
    r = csv.reader(f); next(r)
    ref = [gmpy2.mpfr(row[1]) for row in r]
# NOTE: ref parsed at default 53-bit context below would round; redo at 2100
with gmpy2.context(precision=2100, round=gmpy2.RoundToNearest):
    ref = [gmpy2.mpfr(row[1]) for row in csv.reader(open('reference.csv')).__iter__() if False] or None
with open('reference.csv') as f:
    r = csv.reader(f); next(r)
    ref_str = [row[1] for row in r]
with gmpy2.context(precision=2100, round=gmpy2.RoundToNearest):
    ref = [gmpy2.mpfr(s) for s in ref_str]

def run(expr_name, body, bits=256, steps=399):
    with gmpy2.context(precision=bits, round=gmpy2.RoundToNearest):
        x = gmpy2.mpfr('0.1', precision=bits)
        fb = -1
        errs = {}
        for n in range(steps + 1):
            if n: x = body(x)
            with gmpy2.context(precision=2100, round=gmpy2.RoundToNearest):
                e = float(abs(gmpy2.mpfr(x) - ref[n]))
            if fb < 0 and e > 1e-6: fb = n
            if n in (240, 241, 242): errs[n] = e
    return fb, errs

variants = {
    "4*x*(1-x)      ": lambda x: 4 * x * (1 - x),
    "4*(x*(1-x))    ": lambda x: 4 * (x * (1 - x)),
    "x*(4-4*x)      ": lambda x: x * (4 - 4 * x),
    "4*x-4*x*x      ": lambda x: 4 * x - 4 * x * x,
    "x+x+x+x style  ": lambda x: (x + x + x + x) * (1 - x),
}
for name, body in variants.items():
    fb, errs = run(name, body)
    print(f"{name}: first_bad={fb}  err(240)={errs[240]:.2e} err(241)={errs[241]:.2e} err(242)={errs[242]:.2e}")

# clean cross-check gmpy2-256 vs mpmath-256 at step 200: 300 digits covers the
# exact decimal expansion of a 256-bit binary fraction (~258 decimal places)
with gmpy2.context(precision=256, round=gmpy2.RoundToNearest):
    x = gmpy2.mpfr('0.1', precision=256)
    for n in range(200): x = 4 * x * (1 - x)
    g = x
mpmath.mp.prec = 256
y = mpmath.mpf('0.1')
for n in range(200): y = 4 * y * (1 - y)
with gmpy2.context(precision=2100, round=gmpy2.RoundToNearest):
    a = gmpy2.mpfr(g)
    b = gmpy2.mpfr(mpmath.nstr(y, 300))
    print(f"cross-check step 200 (300-digit conversion): |diff| = {float(abs(a-b)):.3e}, bit-identical = {a == b}")
