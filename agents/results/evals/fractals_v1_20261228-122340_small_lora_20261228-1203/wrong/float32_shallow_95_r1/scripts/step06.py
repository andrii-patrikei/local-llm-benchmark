import numpy as np
print(np.__version__)
print(np.linspace(-2.0, 0.5, 600))
print(np.linspace(-1.25, 1.25, 600))
# test grid signature
print([x for x in dir(np) if not x.startswith('_')])
# try with float64
print(np.float64(1.0))
print(np.float64(-0.743643887037151))
print(np.float64(0.131825904205330))
