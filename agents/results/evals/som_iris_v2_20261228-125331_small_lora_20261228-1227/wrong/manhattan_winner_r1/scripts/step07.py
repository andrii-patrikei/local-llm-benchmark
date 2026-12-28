import numpy as np, som_lab
print("som_lab.schedule(0,10000,(0.5,0.01),(3.0,0.5))", som_lab.schedule(0,10000,(0.5,0.01),(3.0,0.5)))
print("som_lab.schedule(9999,10000,(0.5,0.01),(3.0,0.5))", som_lab.schedule(9999,10000,(0.5,0.01),(3.0,0.5)))
# tiny hand: steps 0,1 alpha 0.5,0.01 sigma 3.0,0.5 init W0=[[0,0,0,0],[1,1,1,1]] X0=[0,0,0,0],X1=[1,0,0,0]
W=np.array([[0,0,0,0],[1,1,1,1]],float)
for t in range(2):
    a,s=som_lab.schedule(t,10, (0.5,0.01),(3.0,0.5))
    print(t, "a", a, "s", s)
    idx=t
    d2=np.sum((np.array(X0)-W[idx])**2,axis=1)
    print("BMU", np.argmin(d2), "W", W)
    W+=a*(np.array(X0[idx])-W[int(np.argmin(d2))])
print("final", W)
