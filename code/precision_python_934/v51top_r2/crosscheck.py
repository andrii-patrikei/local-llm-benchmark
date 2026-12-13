"""Bit-level cross-check: gmpy2 vs mpmath trajectories, comparing exact _mpf_ tuples."""
import gmpy2, mpmath

STEPS = 400

def traj_gmpy2(bits):
    c = gmpy2.get_context(); c.precision = bits; c.round = gmpy2.RoundToNearest
    x = gmpy2.mpfr("0.1", precision=bits)
    t = []
    for n in range(STEPS):
        t.append(x); x = 4*x*(1-x)
    return t

def traj_mpmath(bits):
    oldp = mpmath.mp.prec
    mpmath.mp.prec = bits
    x = mpmath.mpf("0.1")
    t = []
    for n in range(STEPS):
        t.append(x); x = 4*x*(1-x)
    mpmath.mp.prec = oldp
    return t

for bits in (128, 256):
    tg, tm = traj_gmpy2(bits), traj_mpmath(bits)
    same = sum(1 for n in range(STEPS)
               if (tg[n]._mpf_[0], int(tg[n]._mpf_[1]), tg[n]._mpf_[2])
                  == (tm[n]._mpf_[0], int(tm[n]._mpf_[1]), tm[n]._mpf_[2]))
    print(f"{bits} bits: bit-identical (sign, mantissa, exponent) at {same}/{STEPS} steps")
