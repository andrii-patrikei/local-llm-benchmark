"""Stage 1: reference (gmpy2 @2048 bits) + accuracy runs + errors.csv/accuracy.csv."""
import csv, os, sys
from decimal import Decimal, Context
import gmpy2, mpmath

STEPS = 400
REF_BITS = 2048

def make_reference(path="reference.csv"):
    if os.path.exists(path):
        print("reference.csv exists, reusing")
        return
    ctx = gmpy2.context(precision=REF_BITS)
    with ctx:
        x = gmpy2.mpfr("0.1")          # from STRING at 2048 bits
        vals = []
        for _ in range(STEPS):
            vals.append(x)
            x = 4*x*(1 - x)
    c60 = Context(prec=60)
    with open(path, "w") as f:
        f.write("step,x\n")
        for n, v in enumerate(vals):
            s = str(v)
            if n == 0:
                print("ref x0 str digit count:", len(s.replace(".","").lstrip("-")))
            f.write(f"{n},{c60.plus(Decimal(s))}\n")
    print("reference.csv written (400 steps, 60 sig digits)")

def load_reference(path="reference.csv"):
    mpmath.mp.prec = 1000              # parse error ~1e-300: negligible vs 1e-60 storage floor
    refs = []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            refs.append(mpmath.mpf(row["x"]))
    return refs

# ---- runs: x0 always from STRING "0.1" at target precision ----
def run_float():
    x = float("0.1")
    out = []
    for _ in range(STEPS):
        out.append(x)
        x = 4.0*x*(1.0 - x)
    return out

def run_gmpy2(bits):
    ctx = gmpy2.context(precision=bits)   # round-to-nearest is the default
    with ctx:
        x = gmpy2.mpfr("0.1")
        out = []
        for _ in range(STEPS):
            out.append(x)
            x = 4*x*(1 - x)
    return out

def run_mpmath(bits):
    mpmath.mp.prec = bits
    x = mpmath.mpf("0.1")
    out = []
    for _ in range(STEPS):
        out.append(x)
        x = 4*x*(1 - x)
    mpmath.mp.prec = 53
    return out

def to_mpf(v):
    """Exact conversion of a run value to mpmath mpf (work prec 300)."""
    if isinstance(v, float):
        return mpmath.mpf(v)              # exact
    if isinstance(v, gmpy2.mpfr):
        return mpmath.mpf(v._mpf_)        # exact: (sign, mpz mant, exp, bits); str() is shortest round-trip
    return v                              # already mpmath mpf

def main():
    make_reference()
    refs = load_reference()
    assert len(refs) == STEPS

    runs = [
        ("Python-float",  53,  run_float()),
        ("Python-gmpy2", 128,  run_gmpy2(128)),
        ("Python-gmpy2", 256,  run_gmpy2(256)),
        ("Python-mpmath",128,  run_mpmath(128)),
        ("Python-mpmath",256,  run_mpmath(256)),
    ]

    # check for other languages already in errors.csv (step-200 comparison)
    others = {}
    if os.path.exists("errors.csv"):
        with open("errors.csv") as f:
            for row in csv.DictReader(f):
                if not row["language"].startswith("Python") and int(row["bits"]) == 256:
                    others[row["language"]] = float(row["log10_abs_err"]) if row["step"] == "200" else others.get(row["language"])

    err_rows, acc_rows, zeros = [], [], 0
    gmpy2_256_err_at_200 = None
    mpmath.mp.prec = 1000
    one_e_6 = mpmath.mpf("1e-6")
    for lang, bits, vals in runs:
        first_bad = None
        for n, v in enumerate(vals):
            diff = abs(to_mpf(v) - refs[n])
            if diff == 0:
                zeros += 1
                continue
            lg = float(mpmath.log10(diff))
            err_rows.append((lang, bits, n, repr(lg)))
            if first_bad is None and diff > one_e_6:
                first_bad = n
            if lang == "Python-gmpy2" and bits == 256 and n == 200:
                gmpy2_256_err_at_200 = lg
        acc_rows.append((lang, bits, first_bad))
        print(f"{lang} bits={bits}: first_bad_step={first_bad}")

    print("zero-diff steps (excluded from errors.csv):", zeros)
    if others and gmpy2_256_err_at_200 is not None:
        for lang, lg in others.items():
            print(f"step-200 log10-err difference vs {lang}: {abs(gmpy2_256_err_at_200 - lg):.6f}")
    else:
        print("no non-Python 256-bit rows in errors.csv -> step-200 comparison N/A")

    with open("errors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["language","bits","step","log10_abs_err"])
        w.writerows(err_rows)
    with open("accuracy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["language","bits","first_bad_step"])
        w.writerows(acc_rows)
    print(f"errors.csv: {len(err_rows)} rows; accuracy.csv: {len(acc_rows)} rows")

if __name__ == "__main__":
    main()
