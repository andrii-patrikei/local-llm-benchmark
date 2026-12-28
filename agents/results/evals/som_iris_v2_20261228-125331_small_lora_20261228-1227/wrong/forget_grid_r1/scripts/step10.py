import numpy as np
a=np.zeros(150, dtype=bool); b=np.array([True]*150); print(np.logical_or(a, b==0))
a2=np.zeros(40, dtype=bool); b2=np.array([True]*150); a2[np.logical_or(a2, b2==0)] = True  # hack?
print(a2)
