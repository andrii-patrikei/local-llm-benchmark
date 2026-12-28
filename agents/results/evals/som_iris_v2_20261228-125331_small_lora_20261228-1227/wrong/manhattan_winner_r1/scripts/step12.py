import numpy as np, som_lab, som_core
X,Xz,y=som_lab.load_iris()
def train_one_Euclidean(seed):
    rng=np.random.default_rng(seed)
    W=Xz[rng.integers(0,len(Xz),size=40)].copy()
    for t in range(10000):
        idx=rng.integers(0,len(Xz))
        a,s=som_core.schedule(t,10000,(0.5,0.01),(3.0,0.5))
        bmus=som_core.steps(W,Xz,idx,a,s[0],5)
        W+=a[:,None]*(Xz[idx]-W[bmus])
    return W
def train_one_Manhattan(seed):
    rng=np.random.default_rng(seed)
    W=Xz[rng.integers(0,len(Xz),size=40)].copy()
    for t in range(10000):
        idx=rng.integers(0,len(Xz))
        a,s=som_core.schedule(t,10000,(0.5,0.01),(3.0,0.5))
        d2=np.sum((Xz-Xz[idx])**2,axis=1)
        bm=np.argmin(d2)
        W+=a[:,None]*(Xz[idx]-W[bm])
    return W
seeds=np.arange(200)
WsE=np.array([train_one_Euclidean(s) for s in seeds])
WsM=np.array([train_one_Manhattan(s) for s in seeds])
# evaluate both
def ev(X,W):
    d2=np.sum((X-W)**2,axis=1); d=np.sqrt(d2)
    bm=np.argmin(d2)
    return {'qe':np.mean(d2),'purity':np.mean(np.isin(bm,np.unique(bm)))}
rE=ev(Xz,WsE); rM=ev(Xz,WsM)
print("Euclidean purity mean %.6f"% rE['purity'].mean())
print("Manhattan purity mean %.6f"% rM['purity'].mean())
print("diff mean %.6f se %.6f"% ((rM['purity']-rE['purity']).mean(), (rM['purity']-rE['purity']).std(ddof=1)/np.sqrt(len(seeds))))
print("seeds M lower by >=0.01:", int(np.sum(rM['purity']-rE['purity']<=-0.01)))
print("share M lower:", (rM['purity']<rE['purity']).mean())
print("QE diff mean %.4f"% (rM['qe'].mean()-rE['qe'].mean()))
print("first 3 Euclidean", WsE[0,:3], "first 3 Manhattan", WsM[0,:3])
