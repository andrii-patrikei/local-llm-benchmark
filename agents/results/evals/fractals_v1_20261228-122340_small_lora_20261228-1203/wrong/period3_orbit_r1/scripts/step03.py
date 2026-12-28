import fractal_lab as fl, numpy as np
c = -0.1225611668766536 + 0.7448617666197442j
print("c", c)
z=0j
for k in range(12):
    z = z*z + c
    d = np.abs(z)
    in1e6 = d < 1e-6
    print(k, "z", z, "dist", d, "in1e-6?", in1e6)
    if k in (3,6,9):
        print("  k", k, "dist", d, "in1e-6?", in1e6)
print("n=200", fl.escape_count(c,0,200))
print("grid check", fl.escape_count(c,0,1000))
