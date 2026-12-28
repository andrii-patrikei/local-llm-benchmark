import numpy as np, som_lab
W=np.array([[0,0,0,0],[1,1,1,1]],float)
for t in range(2):
    a,s=som_lab.schedule(t,10, (0.5,0.01),(3.0,0.5))
    idx=t
    d2=np.sum((np.array([0,0,0,0])-W[idx])**2,axis=1)
    W+=a*(np.array([0,0,0,0])-W[int(np.argmin(d2))])
print("final", W)  # should be [0,0,0,0] after step0, then step1 BMU 1 -> W becomes [1,1,1,1]
