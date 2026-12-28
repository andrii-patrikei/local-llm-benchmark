import numpy as np
print(np.tile(np.eye(3),(1,150)).shape)
print(np.tile(np.eye(3),(150,1)).shape)
print(np.tile(np.eye(3),(3,1)).shape)
X=np.array([[1,2],[3,4]])
print(np.hstack([X,np.tile(np.eye(2),(1,2))]).shape)
