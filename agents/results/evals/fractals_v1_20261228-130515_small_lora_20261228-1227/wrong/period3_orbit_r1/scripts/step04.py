import numpy as np, fractal_lab
c_re = -0.1225611668766536
c_im = 0.7448617666197442
c = complex(c_re,c_im)
print("c=",c)
print("c^2=", c**2)
print("c^2+c=", c**2+c)
print("abs(c^2+c)=", abs(c**2+c))
# check loop fresh
z=0j
for k in range(13):
    z = z*z + c
    print(f"k={k} z={z} |z|={abs(z):.2e}")
