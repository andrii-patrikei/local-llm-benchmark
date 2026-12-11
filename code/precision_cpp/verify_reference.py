"""Independent check of reference.csv (stdlib only, no MPFR).

1) decimal.Decimal orbit at 80 significant digits vs the 60-digit reference
   strings, steps 0..80  -> max |diff| must be < 1e-57.
2) float64 orbit vs reference -> first step with |diff| > 1e-6 must match
   the C++ double run (first_bad_step in accuracy.csv).
3) all reference values in (0, 1).
"""
import csv
from decimal import Decimal, getcontext

getcontext().prec = 80

ref = {}
with open("reference.csv") as f:
    for row in csv.DictReader(f):
        ref[int(row["step"])] = row["x"]
assert len(ref) == 400, len(ref)

# (3) range check
for n, s in ref.items():
    v = Decimal(s)
    assert Decimal(0) < v < Decimal(1), (n, s)

# (1) decimal orbit vs reference strings, steps 0..80
xd = Decimal("0.1")
maxdiff = Decimal(0)
worst = -1
for n in range(81):
    diff = abs(xd - Decimal(ref[n]))
    if diff > maxdiff:
        maxdiff, worst = diff, n
    xd = 4 * xd * (1 - xd)
print(f"(1) decimal(80 digits) vs reference: max |diff| = {maxdiff:.3e} at step {worst}")
assert maxdiff < Decimal("1e-57"), "reference does not match independent decimal orbit"

# (2) float64 orbit vs reference (converted to float), first bad step
xf = 0.1
first_bad = -1
for n in range(400):
    diff = abs(xf - float(Decimal(ref[n])))
    if diff > 1e-6:
        first_bad = n
        break
    xf = 4.0 * xf * (1.0 - xf)
print(f"(2) float64 vs reference: first_bad_step = {first_bad}")

# compare with accuracy.csv
with open("accuracy.csv") as f:
    acc = {int(r["bits"]): int(r["first_bad_step"]) for r in csv.DictReader(f)}
print("accuracy.csv:", acc)
assert acc[53] == first_bad, (acc[53], first_bad)
print("ALL CHECKS PASSED")
