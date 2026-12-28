import numpy as np, som_lab as sl
X,Xz,y=sl.load_iris()
Ws=sl.train_many(Xz, range(200))
print("Ws", Ws.shape)
def misclass(W):
    d2=sl.distances(Xz,W)
    assign=np.argmin(d2,axis=1)
    # majority per node
    maj={}
    for a in np.unique(assign):
        _,c=np.unique(y[assign==a],return_counts=True)
        maj[a]=c.max()
    mask=np.zeros(150,bool)
    for a in np.unique(assign):
        mask[assign==a]=maj[a]==0
    return mask

def other_prox(W, r=None):
    d2=sl.distances(Xz,W)
    if r is None: r=1.0
    # z-scored threshold: use r in Xz units
    # sample has other species within radius if any sample of other class within distance
    return np.all(d2[:,None,:]<r,axis=1)

def nearest_other(W):
    d2=sl.distances(Xz,W)
    assign=np.argmin(d2,axis=1)
    other=np.full(150,np.nan)
    for i in range(150):
        if y[i]!=y[assign[i]]:
            other[i]=d2[i,assign[i]]
    return other

def nearest_same(W):
    d2=sl.distances(Xz,W)
    assign=np.argmin(d2,axis=1)
    return np.array([d2[i,assign[i]] for i in range(150)])

for seed in range(200):
    W=Ws[seed]
    mask=misclass(W)
    print(f"seed {seed} mis: {mask.sum()}/150, purity={sl.evaluate(Xz,W,y,8,5)['purity']:.4f}")
    # first 10 misclassified samples
    mi=np.where(mask)[0]
    print(f"  mis indices {mi[:10]}")
    if len(mi):
        print(f"  prox r=1.0: {(other_prox(W,1.0)[mi]).mean():.4f} other, {(other_prox(W,0.5)[mi]).mean():.4f} r=0.5")
        print(f"  nearest other mean {np.nanmean(nearest_other(W)[mi]):.4f}, nearest same mean {np.nanmean(nearest_same(W)[mi]):.4f}")
        print(f"  mean QE mis {d2[mi].mean():.4f} vs correct {d2[~mask].mean():.4f}")
