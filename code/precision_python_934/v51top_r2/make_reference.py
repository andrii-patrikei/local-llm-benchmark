"""Reference: logistic map x(n+1)=4*x(n)*(1-x(n)), x(0)=0.1, steps 0..399.
gmpy2 at 2048 bits, saved with 60 significant digits. Cross-checked against mpmath."""
import gmpy2, mpmath, csv

STEPS = 400
ctx = gmpy2.get_context()
old = ctx.precision
ctx.precision = 2048
ctx.round = gmpy2.RoundToNearest

x = gmpy2.mpfr("0.1", precision=2048)   # x0 from the STRING "0.1" at 2048 bits
ref_str = []
for n in range(STEPS):
    ref_str.append(format(x, ".59e"))   # 60 significant digits
    x = 4 * x * (1 - x)

with open("reference.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "x"])
    for n, s in enumerate(ref_str):
        w.writerow([n, s])

# --- independent cross-check: mpmath at 2048 bits, compare 60-digit strings ---
oldp = mpmath.mp.prec
mpmath.mp.prec = 2048
y = mpmath.mpf("0.1")
mismatch = 0
for n in range(STEPS):
    if mpmath.nstr(y, 60) != mpmath.nstr(mpmath.mpf(ref_str[n]), 60):
        mismatch += 1
    y = 4 * y * (1 - y)
mpmath.mp.prec = oldp
ctx.precision = old

print("reference.csv written: 400 rows, 60 significant digits")
print("gmpy2-2048 vs mpmath-2048: mismatches at 60 digits =", mismatch)
print("x(0)   =", ref_str[0][:40])
print("x(399) =", ref_str[399][:40])
