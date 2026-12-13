import sys, gmpy2, mpmath
lib = sys.argv[1]
P = int(sys.argv[2])
if lib == 'gmpy2':
    with gmpy2.context(precision=P):
        x = gmpy2.mpfr('0.1')
        for n in range(400):
            print(n, format(x, '.30e'))
            x = 4 * x * (1 - x)
else:
    mp = mpmath.mp
    mp.prec = P
    x = mp.mpf('0.1')
    for n in range(400):
        print(n, mp.nstr(x, 30))
        x = 4 * x * (1 - x)
