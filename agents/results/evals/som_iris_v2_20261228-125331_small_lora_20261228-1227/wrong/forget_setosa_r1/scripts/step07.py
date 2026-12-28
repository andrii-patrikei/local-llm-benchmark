import numpy as np
a = np.array([30,31,32,33,34,35,36,37,38,39])
b = [30,31,32,33,34,35,36,37,38,39]
print(type(a), type(b))
print(np.isin(a, b), np.isin(b, a))
c = np.array([30,31,32,33,34,35,36,37,38,39], dtype=int)
print(np.isin(a, c), np.isin(c, a))
print(np.isin(np.int64(30), [30]))
