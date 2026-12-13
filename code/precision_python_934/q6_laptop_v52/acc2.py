import gmpy2, mpmath as mp
import numpy as np

STEPS = 400
with gmpy2.context(precision=2048):
    x = gmpy2.mpfr("0.1")
    ref = [x]
    for _ in range(STEPS - 1):
        x = 4 * x * (1 - x)
        ref.append(x)

def run_gmpy2(p):
    with gmpy2.context(precision=p):
        x = gmpy2.mpfr("0.1")
        vals = [x]
        for _ in range(STEPS - 1):
            x = 4 * x * (1 - x)
            vals.append(x)
    return vals

def run_mpmath(p):
    mp.mp.prec = p
    x = mp.mpf("0.1"); four, one = mp.mpf(4), mp.mpf(1)
    vals = [x]
    for _ in range(STEPS - 1):
        x = four * x * (one - x)
        vals.append(x)
    with gmpy2.context(precision=2048):
        return [gmpy2.mpfr(str(v), precision=2048) for v in vals]

def err_curve(vals):
    with gmpy2.context(precision=2048):
        return np.array([abs(float(v - r)) for v, r in zip(vals, ref)])

# check 256-bit in full precision domain
for p in (128, 256):
    e = err_curve(run_gmpy2(p))
    fb = next((n for n in range(STEPS) if e[n] > 1e-6), -1)
    print(f"gmpy2 {p}: first_bad={fb}; errors near threshold:",
          [f"{e[n]:.2e}" for n in range(max(0,fb-2), fb+3)])

# full-precision check of mpmath too
for p in (128, 256):
    e = err_curve(run_mpmath(p))
    fb = next((n for n in range(STEPS) if e[n] > 1e-6), -1)
    print(f"mpmath {p}: first_bad={fb}, err[200]={e[200]:.3e}")

# float run: exact conversion of each float to 2048-bit
x = 0.1
fv = [x]
for _ in range(STEPS - 1):
    x = 4.0 * x * (1.0 - x)
    fv.append(x)
with gmpy2.context(precision=2048):
    e = np.array([abs(float(gmpy2.mpfr(v) - r)) for v, r in zip(fv, ref)])
fb = next((n for n in range(STEPS) if e[n] > 1e-6), -1)
print(f"float: first_bad={fb}, err[200]={e[200]:.3e}")
