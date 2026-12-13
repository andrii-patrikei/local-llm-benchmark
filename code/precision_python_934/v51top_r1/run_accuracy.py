import csv, os, math, decimal
import gmpy2
import mpmath

STEPS = 400
THRESH = 1e-6

# ---------- 2. Reference: gmpy2 at 2048 bits ----------
if os.path.exists('reference.csv'):
    print('reference.csv exists, using it')
    ref_str = [l.split(',')[1].strip() for l in open('reference.csv').read().splitlines()[1:]]
    assert len(ref_str) == STEPS
else:
    with gmpy2.context(precision=2048):
        x = gmpy2.mpfr('0.1')          # decimal string -> correctly rounded 2048-bit value
        rows = []
        for n in range(STEPS):
            d = decimal.Decimal(str(x))
            with decimal.localcontext() as c:
                c.prec = 60
                rows.append((n, str(+d)))   # 60 significant digits
            x = 4 * x * (1 - x)
    with open('reference.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'x'])
        w.writerows(rows)
    print('reference.csv written (2048-bit gmpy2, 60 sig digits)')
    ref_str = [r[1] for r in rows]

# reference parsed at 512 bits (60 sig digits ~ 199 bits, so exact at 512)
with gmpy2.context(precision=512):
    ref_mpfr = [gmpy2.mpfr(s) for s in ref_str]
ref_float = [float(s) for s in ref_str]

mp = mpmath.mp
with mp.workprec(512):
    ref_mpf = [mp.mpf(s) for s in ref_str]

# ---------- 3. Accuracy runs ----------
def first_bad(errs):
    for n, e in enumerate(errs):
        if e > THRESH:
            return n
    return ''

runs = []

# plain float (53 bits), x0 from string
x = float('0.1')
errs = []
for n in range(STEPS):
    errs.append(abs(x - ref_float[n]))
    x = 4 * x * (1 - x)
runs.append(('Python-float', 53, errs))

# gmpy2 at 128 and 256
for P in (128, 256):
    with gmpy2.context(precision=P):
        x = gmpy2.mpfr('0.1')
        errs = []
        for n in range(STEPS):
            with gmpy2.context(precision=512):   # subtract at high prec, exact
                errs.append(float(abs(x - ref_mpfr[n])))
            x = 4 * x * (1 - x)
    runs.append(('Python-gmpy2', P, errs))

# mpmath at 128 and 256
for P in (128, 256):
    mp.prec = P
    x = mp.mpf('0.1')
    errs = []
    for n in range(STEPS):
        with mp.workprec(512):
            errs.append(float(abs(x - ref_mpf[n])))
        x = 4 * x * (1 - x)
    mp.prec = 53
    runs.append(('Python-mpmath', P, errs))

# ---------- 5. Save CSVs (append if exist) ----------
def append_csv(path, header, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)
    return new

err_rows, acc_rows = [], []
for lang, bits, errs in runs:
    for n, e in enumerate(errs):
        err_rows.append([lang, bits, n, '' if e == 0 else f'{math.log10(e):.12g}'])
    acc_rows.append([lang, bits, first_bad(errs)])

new1 = append_csv('errors.csv', ['language', 'bits', 'step', 'log10_abs_err'], err_rows)
new2 = append_csv('accuracy.csv', ['language', 'bits', 'first_bad_step'], acc_rows)
print(f'errors.csv {"created" if new1 else "appended"} ({len(err_rows)} rows)')
print(f'accuracy.csv {"created" if new2 else "appended"} ({len(acc_rows)} rows)')
for r in acc_rows:
    print('first_bad:', r)

# ---------- step-200 comparison with other languages in errors.csv ----------
langs = set()
if os.path.exists('errors.csv'):
    for row in csv.DictReader(open('errors.csv')):
        langs.add(row['language'])
others = sorted(l for l in langs if not l.startswith('Python'))
print('languages in errors.csv:', sorted(langs))
print('non-Python languages to compare at step 200:', others if others else 'NONE -> comparison skipped')
