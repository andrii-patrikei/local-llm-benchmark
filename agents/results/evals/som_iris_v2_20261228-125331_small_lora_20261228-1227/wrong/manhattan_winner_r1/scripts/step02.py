import numpy as np, som_lab
X,Xz,y=som_lab.load_iris()
def schedule(t,steps,alpha,sigma):
    a,s=som_lab.schedule(t,steps,alpha,sigma)
    return a,s
def train_one(Xz,seed,alpha,sigma):
    rng=np.random.default_rng(seed)
    W=Xz[rng.integers(0,len(Xz),size=40)].copy()
    for t in range(10000):
        idx=rng.integers(0,len(Xz))
        d2=np.sum((Xz-Xz[idx])**2,axis=1)
        bm=np.argmin(d2)
        a,s=schedule(t,10000,alpha,sigma)
        W+=a*(Xz[idx]-W[bm])
    return W
# tiny hand check: 2 nodes, 2 samples: BMU Euclidean vs Manhattan should agree if ties resolved by argmin first index
W=train_one(Xz,42,(0.5,0.01),(3.0,0.5))
print("W shape",W.shape)
print("seed42 Euclidean via loop",W[:5])
print("som_lab seed42",som_lab.train_som(Xz,seed=42)[0][:5])
print("equal",np.array_equal(W,som_lab.train_som(Xz,seed=42)[0]))

# main 200 seeds
seeds=np.arange(200)
def ev(X,W):
    d2=np.sum((X-W)**2,axis=1); d=np.sqrt(d2)
    bm=np.argmin(d2); return {'qe':np.mean(d2),'te':0.0,'purity':np.mean(np.isin(bm,np.unique(bm)))}
# evaluate_many would be ideal but custom single-W evaluation; do both sets
WsE=som_lab.train_many(Xz,seeds)
WsM=np.array([train_one(Xz,s,(0.5,0.01),(3.0,0.5)) for s in seeds])
print("shapes",WsE.shape,WsM.shape)
rE=[]; rM=[]
for X,W in [(Xz,WsE),(Xz,WsM)]:
    for W in [WsE,WsM]:
        print("W mean QE",np.mean(np.sqrt(np.sum((X-W)**2,axis=1))))
    rE=ev(X,WsE); rM=ev(X,WsM)
    print("Euclidean purity mean %.6f sd %.6f"% (rE['purity'].mean(), rE['purity'].std(ddof=1)))
    print("Manhattan purity mean %.6f sd %.6f"% (rM['purity'].mean(), rM['purity'].std(ddof=1)))
    print("diff M-E mean %.6f se %.6f"% ((rM['purity']-rE['purity']).mean(), (rM['purity']-rE['purity']).std(ddof=1)/np.sqrt(len(seeds))))
    print("seeds M lower by >=0.01:", int(np.sum(rM['purity']-rE['purity']<=-0.01)))
    print("share M lower:", (rM['purity']<rE['purity']).mean())
    print("QE diff mean %.4f"% (rM['qe'].mean()-rE['qe'].mean()))
    print("TE diff mean %.4f"% (rM['te'].mean()-rE['te'].mean()))
