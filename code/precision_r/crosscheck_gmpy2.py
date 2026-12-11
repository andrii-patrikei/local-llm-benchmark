#!/usr/bin/env python3
"""Review check (written during review, not by the model).

Why do C++ and R disagree at 256 bits (first bad step 242 vs 241)?
Recompute the 256-bit orbit with gmpy2 (also MPFR) in two ways:
  pure: every operation rounded to p bits (what R/Rmpfr does)
  wide: 1 - x kept at 2048 bits, only the product rounded to p (what the C++ code does,
        because its scratch variable `tmp` is allocated at the reference precision)
"""
import gmpy2
from gmpy2 import mpfr

def first_bad(p, wide_tmp, steps=300, tol_log10=-6):
    with gmpy2.context(precision=2048):
        ref = [mpfr("0.1")]
        for _ in range(steps):
            ref.append(4 * ref[-1] * (1 - ref[-1]))
    with gmpy2.context(precision=p):
        x = mpfr("0.1")
    for i in range(steps):
        with gmpy2.context(precision=2048):
            e = abs(x - ref[i])
            if e and gmpy2.log10(e) > tol_log10:
                return i
            t = 1 - x if wide_tmp else None
        with gmpy2.context(precision=p):
            if not wide_tmp:
                t = 1 - x
            x = (4 * x) * t
    return None

for p in (128, 256):
    print(f"{p} bits: pure = {first_bad(p, False)}, wide temp = {first_bad(p, True)}")
# Output: 128 bits: pure = 115, wide temp = 115
#         256 bits: pure = 241, wide temp = 242
