import numpy as np
c = -0.1225611668766536+0.7448617666197442j
print("c^2=", c**2)
print("c^2+c=", c**2+c)
z=0j
vals=[]
for k in range(13):
    z = z*z + c
    vals.append(abs(z))
print("|z| steps 0..12:", vals)
print("third-step |z|:", vals[3::3])
print("all third-step <1e-6?", all(v<1e-6 for v in vals[3::3]))
