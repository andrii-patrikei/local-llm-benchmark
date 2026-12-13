import gmpy2
gmpy2.get_context().precision = 2048
x = gmpy2.mpfr("0.1", 2048)          # from the STRING "0.1", never from a float
rows = ["step,x"]
for n in range(400):
    rows.append(f"{n},{format(x, '.60g')}")
    x = 4 * x * (1 - x)
with open("reference.csv", "w") as f:
    f.write("\n".join(rows) + "\n")
print("reference.csv written, 400 steps, 2048-bit gmpy2, 60 sig digits")
