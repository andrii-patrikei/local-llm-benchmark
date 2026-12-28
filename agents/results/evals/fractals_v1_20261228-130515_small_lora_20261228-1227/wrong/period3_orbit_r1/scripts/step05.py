import numpy as np
c = -0.1225611668766536+0.7448617666197442j
z = c
print("z (c)=", z)
z = z*z + c
print("z after z*z+c=", z)
print("c**2+c=", c**2+c)
print("abs", abs(z), abs(c**2+c))
