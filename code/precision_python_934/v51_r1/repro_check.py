import gmpy2, hashlib
gmpy2.set_context(gmpy2.context(precision=2048))
x = gmpy2.mpfr("0.1", 2048)
lines = ["step,x"]
for n in range(400):
    lines.append(f"{n},{x:.59e}")
    x = 4 * x * (1 - x)
Recomputed = "\n".join(lines) + "\n"
original = open("reference.csv").read()
print("reference.csv md5 match:", hashlib.md5(Recomputed.encode()).hexdigest() == hashlib.md5(original.encode()).hexdigest())
