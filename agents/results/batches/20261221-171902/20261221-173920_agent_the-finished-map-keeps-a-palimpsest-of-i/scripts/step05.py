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

stats=[]
for seed in range(20):
    # Reading B: within-run
    W5,W10=snap(seed)
    b5=np.argmin(som_lab.distances(Xz,W5),axis=1); b10=np.argmin(som_lab.distances(Xz,W10),axis=1)
    ch=b5!=b10
    dr=(b10//cols)-(b5//cols); dc=(b10%cols)-(b5%cols); disp=np.sqrt(dr**2+dc**2)
    dset=disp[ch & is_set]; dvv=disp[ch & is_vv]
    stats.append(("B", dset.mean(), (dset<=1).mean(), len(dset), dvv.mean(), (dvv<=1).mean(), len(dvv)))
    # Reading A: paired runs
    Wa,_=som_lab.train_som(Xz,steps=5000,seed=seed)
    ba=som_lab.node_species(Xz,Wa,y); b10a=b10
    cha=ba!=b10a
    dra=(b10a//cols)-(ba//cols); dca=(b10a%cols)-(ba%cols); dispa=np.sqrt(dra**2+dca**2)
    dsa=dispa[cha & is_set]; dva=dispa[cha & is_vv]
    stats.append(("A", dsa.mean(), (dsa<=1).mean(), len(dsa), dva.mean(), (dva<=1).mean(), len(dva)))

for rd in ["A","B"]:
    sub=[s for s in stats if s[0]==rd]
    dm=np.array([s[1] for s in sub]); fm=np.array([s[2] for s in sub]); n=np.array([s[3] for s in sub])
    print(rd, "setosa changed: total %d, disp mean over seeds %.2f (range %.2f-%.2f), frac disp<=1 mean %.2f (range %.2f-%.2f)"
          % (n.sum(), dm.mean(), dm.min(), dm.max(), fm.mean(), fm.min(), fm.max()))