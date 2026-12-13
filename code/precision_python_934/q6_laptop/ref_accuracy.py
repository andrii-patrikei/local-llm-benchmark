import csv, math, os, warnings
from decimal import Decimal
import gmpy2
from gmpy2 import mpfr
import mpmath as mp

STEPS = 400
THRESH = 1e-6

def gmpy2_ctx(prec):
    """gmpy2 arithmetic rounds to the current context (default 53 bits!)."""
    return gmpy2.local_context(precision=prec)

# ---- 2. Reference: gmpy2 at 2048 bits ----
if os.path.exists("reference.csv"):
    with open("reference.csv") as f:
        rows = list(csv.DictReader(f))
    with gmpy2_ctx(2048):
        ref = [mpfr(r["x"], 2048) for r in rows]
    print("loaded reference.csv,", len(ref), "values (60-digit round trip)")
else:
    with gmpy2_ctx(2048):
        x = mpfr("0.1", 2048)          # string -> 2048 bits, round-nearest
        four, one = mpfr(4, 2048), mpfr(1, 2048)
        ref = []
        for n in range(STEPS):
            ref.append(x)
            x = four * x * (one - x)
    with open("reference.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "x"])
        for n in range(STEPS):
            w.writerow([n, f"{ref[n]:.59e}"])   # 60 significant digits
    print("wrote reference.csv (gmpy2 2048 bits)")
assert len(ref) == STEPS
assert ref[0].precision == 2048 and ref[1].precision == 2048
print("ref[1] first 45 digits:", f"{ref[1]:.44e}")

# ---- independent check: closed form x(n)=sin^2(2^n*asin(sqrt(0.1))) via mpmath ----
with mp.workprec(2400):   # extra bits so 2^n*arg keeps ~2048-bit accuracy in sin
    a = mp.asin(mp.sqrt(mp.mpf("0.1")))
    for n in (0, 10, 100, 200, 399):
        s = mp.sin(a * mp.mpf(2) ** n)
        cf = s * s
        d = abs(cf - mp.mpf(f"{ref[n]:.699e}"))  # 700 digits represent a 2048-bit value exactly
        print(f"closed-form check n={n}: |cf-ref| = {mp.nstr(d, 3)}")
        assert d < mp.mpf("1e-300"), "reference mismatch!"

# ---- 3. Accuracy runs ----
def run_float():
    x = float("0.1")
    out = []
    for n in range(STEPS):
        out.append(x)
        x = 4.0 * x * (1.0 - x)
    return out

def run_gmpy2(prec):
    with gmpy2_ctx(prec):
        x = mpfr("0.1", prec)
        four, one = mpfr(4, prec), mpfr(1, prec)
        out = []
        for n in range(STEPS):
            out.append(x)
            x = four * x * (one - x)
    return out

def run_mpmath(prec):
    with mp.workprec(prec):    # mpmath 1.3.0 default context is only 53 bits
        x = mp.mpf("0.1")
        four, one = mp.mpf(4), mp.mpf(1)
        out = []
        for n in range(STEPS):
            out.append(x)
            x = four * x * (one - x)
    return out

def exact_str(v, lang):
    """Decimal string with enough digits to represent v EXACTLY.
    repr() is NOT enough: it is the shortest round-trip form ('0.1'), not the
    exact value. A p-bit binary rational needs ~p+10 decimal digits."""
    if lang == "Python-float":
        return str(Decimal(v))                # exact decimal expansion of the double
    if lang == "Python-gmpy2":
        return f"{v:.349e}"                   # 350 sig digits >= ~260 needed for 256 bits
    return mp.nstr(v, 350, strip_zeros=False) # mpmath mpf

runs = [
    ("Python-float",  53,  run_float),
    ("Python-gmpy2", 128,  lambda: run_gmpy2(128)),
    ("Python-gmpy2", 256,  lambda: run_gmpy2(256)),
    ("Python-mpmath", 128, lambda: run_mpmath(128)),
    ("Python-mpmath", 256, lambda: run_mpmath(256)),
]

err_rows, acc_rows = [], []
with gmpy2_ctx(2048):
    for lang, bits, fn in runs:
        vals = fn()
        first_bad = None
        for n in range(STEPS):
            v = mpfr(exact_str(vals[n], lang), 2048)   # exact conversion
            d = float(abs(v - ref[n]))                 # exact diff at 2048 bits
            if d == 0.0:
                d = 5e-324
            err_rows.append([lang, bits, n, repr(math.log10(d))])
            if first_bad is None and d > THRESH:
                first_bad = n
        acc_rows.append([lang, bits, first_bad if first_bad is not None else "none"])
        print(f"{lang} bits={bits}: first step |err|>1e-6 -> {first_bad}")

def append_csv(path, header, rows):
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(header)
        w.writerows(rows)

append_csv("errors.csv", ["language","bits","step","log10_abs_err"], err_rows)
append_csv("accuracy.csv", ["language","bits","first_bad_step"], acc_rows)
print(f"appended errors.csv ({len(err_rows)} rows) and accuracy.csv ({len(acc_rows)} rows)")
