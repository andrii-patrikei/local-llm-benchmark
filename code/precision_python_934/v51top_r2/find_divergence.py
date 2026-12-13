
"""Find first divergence between gmpy2 and mpmath (128 bits); judge with exact Fractions."""
import gmpy2, mpmath
from fractions import Fraction

STEPS, BITS = 400, 128

def exact_frac(x):
    s, M, E, p = x._mpf_
    v = Fraction(int(M)) * Fraction(2)**E
    return -v if s else v

def tup(x):
    s, M, E, p = x._mpf_
    return (s, int(M), E)

def tup_val(t):
    s, M, E = t
    v = Fraction(M) * Fraction(2)**E
    return -v if s else v

def round_to_bits(v, bits):
    """Correctly rounded (nearest, ties even) value of positive Fraction v at `bits` bits.
    Returns (sign, M, E), value = s*M*2^E, M odd."""
    num, den = v.numerator, v.denominator
    k = bits - 1 - (num.bit_length() - den.bit_length())
    if k < 0:
        k = 0
    while Fraction(num << k, den) < Fraction(1 << (bits - 1)):
        k += 1
    while Fraction(num << (k + 1), den) >= Fraction(1 << bits):
        k -= 1
    q, r = divmod(num << k, den)
    if 2 * r > den or (2 * r == den and (q & 1)):
        q += 1
    E = -k
    while q % 2 == 0:
        q //= 2
        E += 1
    return (0, q, E)

def traj(kind, bits):
    if kind == "gmpy2":
        c = gmpy2.get_context(); c.precision = bits; c.round = gmpy2.RoundToNearest
        x = gmpy2.mpfr("0.1", precision=bits)
    else:
        oldp = mpmath.mp.prec; mpmath.mp.prec = bits
        x = mpmath.mpf("0.1")
    t = []
    for n in range(STEPS):
        t.append(x); x = 4 * x * (1 - x)
    return t

tg, tm = traj("gmpy2", BITS), traj("mpmath", BITS)

val_same = sum(1 for n in range(STEPS) if exact_frac(tg[n]) == exact_frac(tm[n]))
tup_same = sum(1 for n in range(STEPS) if tup(tg[n]) == tup(tm[n]))
print(f"128 bits: tuple-equal {tup_same}/{STEPS}, value-equal {val_same}/{STEPS}")

if val_same == STEPS:
    print("=> all values identical; tuple differences are mantissa-normalization artifacts only.")
else:
    nv = next(n for n in range(STEPS) if exact_frac(tg[n]) != exact_frac(tm[n]))
    print("first VALUE divergence at step", nv)
    print("  gmpy2 :", tup(tg[nv]))
    print("  mpmath:", tup(tm[nv]))
    # inputs at nv-1 are identical (all earlier steps value-equal); judge that step
    n = nv - 1
    assert n >= 0
    x = exact_frac(tg[n])
    # code: ((4*x)*(1-x)); 4*x is exact (power of 2); 1-x may round; product rounds
    t2_correct = round_to_bits(1 - x, BITS)
    v = Fraction(4) * x * tup_val(t2_correct)
    res_correct = round_to_bits(v, BITS)
    print("judge step", n, "->", nv)
    print("  gmpy2  result correctly rounded?", tup_val(tup(tg[nv])) == tup_val(res_correct))
    print("  mpmath result correctly rounded?", tup_val(tup(tm[nv])) == tup_val(res_correct))
    # sub-step 1-x
    c = gmpy2.get_context(); c.precision = BITS
    g_sub = gmpy2.mpfr(1) - tg[n]
    oldp = mpmath.mp.prec; mpmath.mp.prec = BITS
    m_sub = mpmath.mpf(1) - tm[n]
    mpmath.mp.prec = oldp
    print("  sub-step 1-x: gmpy2 correct?", tup_val(tup(g_sub)) == tup_val(t2_correct),
          "| mpmath correct?", tup_val(tup(m_sub)) == tup_val(t2_correct))
