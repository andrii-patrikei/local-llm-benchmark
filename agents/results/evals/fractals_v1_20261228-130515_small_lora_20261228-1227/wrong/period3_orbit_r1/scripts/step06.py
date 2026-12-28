import numpy as np
c = -0.1225611668766536+0.7448617666197442j
z=0j
for k in range(13):
    z = z*z + c
    print(f"k={k} z={z} abs={abs(z):.2e}")
print("c^2+c=", c**2+c)
