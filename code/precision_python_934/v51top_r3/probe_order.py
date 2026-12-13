import csv, gmpy2, mpmath, math

ref_str = [row["x"] for row in csv.DictReader(open("reference.csv"))]

def first_bad(xs, ref):
    for n in range(400):
        if abs(xs[n] - ref[n]) > 1e-6:
            return n
    return None

def gmpy2_run(bits, order):
    gmpy2.get_context().precision = bits
    x = gmpy2.mpfr("0.1", bits)
    gmpy2.get_context().precision = 2048
    ref = [gmpy2.mpfr(s, 2048) for s in ref_str]
    xs = [x]
    for _ in range(399):
        if order == "a":   x = 4 * x * (1 - x)      # ((4x)(1-x))
        elif order == "b": x = 4 * (x * (1 - x))    # 4(x(1-x))
        elif order == "d": x = 4*x - 4*x*x          # expanded
        xs.append(x)
    return xs, ref

def float_run(order):
    x = float("0.1"); ref = [float(s) for s in ref_str]; xs = [x]
    for _ in range(399):
        if order == "a":   x = 4 * x * (1 - x)
        elif order == "b": x = 4 * (x * (1 - x))
        elif order == "d": x = 4*x - 4*x*x
        xs.append(x)
    return xs, ref

def mpmath_run(bits, order):
    mp = mpmath.mp; old = mp.prec
    mp.prec = bits; x = mp.mpf("0.1")
    mp.prec = 2048; ref = [mp.mpf(s) for s in ref_str]; xs = [x]
    for _ in range(399):
        if order == "a":   x = 4 * x * (1 - x)
        elif order == "b": x = 4 * (x * (1 - x))
        elif order == "d": x = 4*x - 4*x*x
        xs.append(x)
    mp.prec = old
    return xs, ref

print("errors around threshold, 128 bits, order a:")
xs, ref = gmpy2_run(128, "a")
for n in range(108, 120):
    print(n, f"{float(abs(xs[n]-ref[n])):.3e}")

print("\nfirst_bad_step by order (target: float=36, 128=115, 256=242)")
for order in "abd":
    fb_f = first_bad(*float_run(order))
    fb_128 = first_bad(*gmpy2_run(128, order))
    fb_256 = first_bad(*gmpy2_run(256, order))
    fb_m128 = first_bad(*mpmath_run(128, order))
    print(f"order {order}: float={fb_f} gmpy2-128={fb_128} gmpy2-256={fb_256} mpmath-128={fb_m128}")
