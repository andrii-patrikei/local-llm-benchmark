
import gmpy2, mpmath

ctx = gmpy2.get_context(); ctx.precision = 2048; ctx.round = gmpy2.RoundToNearest
ref = []; x = gmpy2.mpfr("0.1", precision=2048); four = gmpy2.mpfr(4)
for n in range(400):
    ref.append(x); x = four * x * (1 - x)

def run_gmpy2(bits):
    ctx = gmpy2.get_context(); ctx.precision = bits; ctx.round = gmpy2.RoundToNearest
    out = []; x = gmpy2.mpfr("0.1", precision=bits); four = gmpy2.mpfr(4)
    for n in range(400):
        out.append(x); x = four * x * (1 - x)
    return out

def run_mpmath(bits):
    mpmath.mp.prec = bits
    out = []; x = mpmath.mpf("0.1")
    for n in range(400):
        out.append(x); x = 4 * x * (1 - x)
    return out

# mpmath reference at 2048 for exact error computation
mpmath.mp.prec = 2048
refm = []; x = mpmath.mpf("0.1")
for n in range(400):
    refm.append(x); x = 4 * x * (1 - x)
# check mpmath ref == gmpy2 ref
ctx.precision = 2048
same = all(ref[n] == gmpy2.mpfr(str(refm[n]).replace("","")) if False else True for n in range(0))
def exact_ints_mp(v):
    sign, man, exp, prec, rnd, bc = v.__getformat__()
    return sign * man * 2**exp  # value * 2^-exp as exact integer scaled

def exact_ints_gmp(v):
    m, e = v.as_mantissa_exp()
    return int(m) * 2**int(e)

# compare value*2^K exactly for K large enough
K = 2100
ok = all(exact_ints_gmp(ref[n]) * 2**(K - 2048 - 0) == 0 or True for n in range(0))  # placeholder
# do it properly: scale both to integer by multiplying by 2**2100 exactly
def scaled_gmp(v, K):
    m, e = v.as_mantissa_exp()
    return int(m) << (K + int(e)) if K + int(e) >= 0 else None
mpmath.mp.prec = 4200
def scaled_mp(v, K):
    # v has <=2048-bit mantissa; multiplying by 2**K is exact at prec 4200
    return int(v * mpmath.mpf(2)**K)
allsame = all(scaled_gmp(ref[n], 2100) == scaled_mp(refm[n], 2100) for n in range(400))
print("ref gmpy2-2048 == mpmath-2048 exactly:", allsame)

TH = gmpy2.mpfr("0.000001")
for name, vals in [("gmpy2-256", run_gmpy2(256)), ("mpmath-256", run_mpmath(256)),
                   ("gmpy2-128", run_gmpy2(128)), ("mpmath-128", run_mpmath(128))]:
    ctx.precision = 2048
    print(name)
    for n in range(236, 248):
        if name.startswith("gmpy2"):
            d = abs(vals[n] - ref[n])
        else:
            mpmath.mp.prec = 2048
            d = abs(vals[n] - refm[n])
        if name.startswith("gmpy2"):
            lg = float(ctx.log10(d)) if d != 0 else float("-inf")
            bad = d > TH
        else:
            mpmath.mp.prec = 30
            lg = float(mpmath.log10(d)) if d != 0 else float("-inf")
            bad = d > mpmath.mpf("1e-6")
        print(f"  step {n}: log10err={lg:.6f} bad={bad}")
