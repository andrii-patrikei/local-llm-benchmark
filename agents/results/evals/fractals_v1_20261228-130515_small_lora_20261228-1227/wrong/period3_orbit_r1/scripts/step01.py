import fractal_lab, numpy as np
print("module ok")
# baseline check
print("escape_count(1,0,500)=", fractal_lab.escape_count(1,0,500))
print("escape_count(-1,0,500)=", fractal_lab.escape_count(-1,0,500))
# compute orbit for given c
c_re = -0.1225611668766536
c_im = 0.7448617666197442
c = complex(c_re, c_im)
z = 0.0+0.0j
print("z0", z)
for k in range(13):
    z = z*z + c
    print(f"step {k} z={z} |z|={abs(z):.2e}")
    if k%3==0:
        print(f"  third step {k} |z|={abs(z):.2e} within 1e-6? {abs(z)<1e-6}")
