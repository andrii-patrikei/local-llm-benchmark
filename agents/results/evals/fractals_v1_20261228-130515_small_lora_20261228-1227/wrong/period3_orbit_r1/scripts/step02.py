import numpy as np
c = -0.1225611668766536+0.7448617666197442j
print("c^2=", c**2)
print("c^2+c=", c**2+c)
print("c*(c+1)=", c*(c+1))
# higher precision decimal check
print("high prec:", (-0.1225611668766536+0.7448617666197442j)**2)
# maybe hypothesis meant orbit of 0 in Julia? z_{n+1}=z_n^2 + c, that's what we did
print("steps 0..12 |z|:", [abs(complex(0.0,0.0)+((0.0+0.0j)**2 if k==1 else (complex(0.0,0.0) if k==2 else complex(0.0,0.0))) + c) for _ in range(13)])
# recompute properly
z=0j
vals=[]
for k in range(13):
    z = z*z + c
    vals.append(abs(z))
print(vals)
print("all third steps <1e-6?", all(vals[3::3]<1e-6))
