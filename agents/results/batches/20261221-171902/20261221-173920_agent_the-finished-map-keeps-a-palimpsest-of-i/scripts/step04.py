import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
is_set = np.array([s=="setosa" for s in y]); is_vv = ~is_set
rows, cols = 8, 5

def snap(seed):
    n=150; rng=np.random.default_rng(seed)
    ir=rng.integers(0,n,size=40); si=rng.integers(0,n,size=10000)
    W=Xz[ir].astype(float)
    r=np.repeat(np.arange(rows),cols).astype(float); c=np.tile(np.arange(cols),rows).astype(float)
    for t in range(10000):
        a,s=som_lab.schedule(t,10000,(0.5,0.01),(3.0,0.5))
        x=Xz[si[t]]; d2=((W-x)**2).sum(axis=1); b=int(np.argmin(d2))
        h=np.exp(-(((r-b//cols)**2+(c-b%cols)**2))/(2*s**2))
        W+=a*h[:,None]*(x-W)
        if t+1==5000: W5=W.copy()
    return W5,W

for seed in [0,1,14]:
    W5,W10=snap(seed)
    b5=np.argmin(som_lab.distances(Xz,W5),axis=1); b10=np.argmin(som_lab.distances(Xz,W10),axis=1)
    ch=b5!=b10
    # grid displacement of changed samples
    dr=(b10//cols)-(b5//cols); dc=(b10%cols)-(b5%cols)
    disp=np.sqrt(dr**2+dc**2)[ch]
    print("seed %2d: changed=%d  displacement setosa mean %.2f, vv mean %.2f; disp<=1: %.0f%%" %
          (seed, ch.sum(), disp[is_set[ch]].mean(), disp[is_vv[ch]].mean(), 100*(disp<=1).mean()))
    # reflection check: is the 5000 map a reflection/relabel of the 10000 map?
    best=1e9
    for flipr in [0,1]:
        for flipc in [0,1]:
            rr=np.flip(np.arange(rows)) if flipr else np.arange(rows)
            cc=np.flip(np.arange(cols)) if flipc else np.arange(cols)
            idx=np.zeros(40,int)
            for k in range(40): idx[k]=(rr[k//cols])*cols+(cc[k%cols])
            perm=idx[b5]  # remapped 5000-node under reflection
            agree=(perm==b10).mean()
            best=max(best,agree)
    print("   best reflection agreement between 5k and 10k maps: %.2f (no-reflection: %.2f)" % (best,(b5==b10).mean()))

# also: how stable are setosa nodes between the two runs of reading A? same check cheap version
W5,_=som_lab.train_som(Xz,steps=5000,seed=14); W10,_=som_lab.train_som(Xz,steps=10000,seed=14)
b5=som_lab.node_species(Xz,W5,y); b10=som_lab.node_species(Xz,W10,y)
dr=(b10//cols)-(b5//cols); dc=(b10%cols)-(b5%cols); disp=np.sqrt(dr**2+dc**2)
ch=b5!=b10
print("reading A seed14: setosa disp mean %.2f, vv %.2f" % (disp[ch][is_set[ch]].mean(), disp[ch][is_vv[ch]].mean()))