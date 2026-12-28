import numpy as np, som_lab
X,Xz,y=som_lab.load_iris()
def train_one(Xz,seed,alpha,sigma):
    rng=np.random.default_rng(seed)
    W=Xz[rng.integers(0,len(Xz),size=40)].copy()
    for t in range(10000):
        idx=rng.integers(0,len(Xz))
        d2=np.sum((Xz-Xz[idx])**2,axis=1)
        bm=np.argmin(d2)
        a,s=som_lab.schedule(t,10000,alpha,sigma)
        W+=a*(Xz[idx]-W[bm])
    return W
seeds=np.arange(200)
WsE_loop=np.array([train_one(Xz,s,(0.5,0.01),(3.0,0.5)) for s in seeds])
WsE_lab=som_lab.train_many(Xz,seeds)
print("loop vs lab equal", np.array_equal(WsE_loop, WsE_lab))
print("mean abs diff", (WsE_loop-WsE_lab).mean(axis=1))
print("max abs diff", np.max(np.abs(WsE_loop-WsE_lab)))
print("first 5 loop", WsE_loop[0,:3])
print("first 5 lab", WsE_lab[0,:3])
