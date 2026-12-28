import numpy as np
a=np.zeros(40, dtype=bool); b=np.array([True]*150); print("a shape", a.shape, "b shape", b.shape); print("a|=(b==0) ???")
try:
    a |= (b==0)
    print("ok", a)
except Exception as e: print("err", e)
# Use loop version
c=np.zeros(40, dtype=bool)
for s in [0,1,2]:
    c |= (b==s)
print("loop c", c)
