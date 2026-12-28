import numpy as np
a=np.eye(3)
print("a",a.shape)
print("tile(150,1)", np.tile(a,(150,1)).shape)
print("tile(1,150)", np.tile(a,(1,150)).shape)
print("tile((150,1))", np.tile(a,(150,1)).shape)
# construct manually
print("manual", np.tile(np.eye(3),(150,1)).shape)
b=np.tile(np.eye(3),(150,1))
print(b.shape)
print("b[:3]")
print(b[:3])
print("b[150:153]")
