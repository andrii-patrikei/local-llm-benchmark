import fractal_lab as fl, numpy as np
c = -0.1225611668766536 + 0.7448617666197442j
print("c", c)
z=0j
print("z0", z)
for k in range(12):
    z = z*z + c
    d = np.abs(z-0)
    print(k, "z", z, "dist", d, "in1e-6?", d<1e-6)
    if k in (3,6,9):
        print("  check", k, "dist", d, "min over 3 steps", min(d))
# second check: also max_iter 200
print("n=200", fl.escape_count(c,0,200))
# check also grid point at c is inside
print("grid check", fl.escape_count(c,0,1000))
