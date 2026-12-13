import gmpy2, mpmath as mp
import numpy as np

def to_mpfr_exact(v, p=2048):
    s, man, exp, bc = v._mpf_
    with gmpy2.context(precision=p):
        r = gmpy2.mpfr(int(man)) * gmpy2.mpfr(2) ** exp   # exact: scaling by power of 2
        return -r if s else r

for p in (128, 256):
    mp.mp.prec = p
    four, one = mp.mpf(4), mp.mpf(1)
    x = mp.mpf("0.1"); mv = [x]
    for _ in range(399):
        x = four * x * (one - x); mv.append(x)
    with gmpy2.context(precision=p):
        x = gmpy2.mpfr("0.1"); gv = [x]
        for _ in range(399):
            x = 4 * x * (1 - x); gv.append(x)
    with gmpy2.context(precision=2048):
        diff = [abs(to_mpfr_exact(a) - b) for a, b in zip(mv, gv)]
    nz = [n for n, d in enumerate(diff) if d != 0]
    print(p, "bits: mpmath vs gmpy2 differing steps:", nz[:10], "count:", len(nz))
