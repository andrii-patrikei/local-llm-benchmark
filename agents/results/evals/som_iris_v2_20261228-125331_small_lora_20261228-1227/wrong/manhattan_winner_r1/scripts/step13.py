import numpy as np, som_core
print("som_core.schedule sig", som_core.schedule.__code__.co_varnames[:som_core.schedule.__code__.co_argcount])
try:
    print(som_core.schedule(0,10000,(0.5,0.01),(3.0,0.5)))
except Exception as e: print("error 4args", e)
try:
    print(som_core.schedule(0,10000,(0.5,0.01),(3.0,0.5)))
except Exception as e: print("error", e)
# tiny correct 2-step test
W=np.array([[0,0,0,0],[1,1,1,1]],float)
for t in range(2):
    a,s=som_core.schedule(t,10,(0.5,0.01),(3.0,0.5))
    print(t, a, s)
    bmus=som_core.steps(W,np.array([0,0,0,0]),np.array([0,1]),a,s[0],5)
    print("BMU", bmus, "W", W)
    W+=a[:,None]*(np.array([0,0,0,0])-W[bmus])
print("final", W)
