import gmpy2, csv
ref=[gmpy2.mpfr(r["x"],2048) for r in csv.DictReader(open("reference.csv"))]
def run(bits, loop_prec):
    gmpy2.get_context().precision=bits; x=gmpy2.mpfr("0.1",bits)
    gmpy2.get_context().precision=loop_prec
    for n in range(400):
        if abs(x-ref[n])>1e-6: return n
        x=4*x*(1-x)
for b in (128,256): print(b, "loop at", b, "bits ->", run(b,b), "| loop at 2048 bits (Qwen's code) ->", run(b,2048))
