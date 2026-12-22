import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
species=['setosa','versicolor','virginica']
idx={s:np.where(y==s)[0] for s in species}
cz={s:Xz[idx[s]].mean(0) for s in species}
dz=np.sqrt(((Xz-np.array([cz[s] for s in y]))**2).sum(1))
Sp=sum(np.cov(Xz[idx[s]].T) for s in species)/3; Sinv=np.linalg.inv(Sp)
dv=Xz-np.array([cz[s] for s in y]); mah=np.sqrt(np.einsum('ij,jk,ik->i',dv,Sinv,dv))
def mm_of(W):
    b=som_lab.node_species(Xz,W,y); maj=np.empty(150,dtype='<U10')
    for k in np.unique(b):
        c,_=np.unique(y[b==k],return_counts=True); maj[b==k]=y[b==k][np.argmax(c)]
    return maj!=y
rec={s:{'eu_m':[],'eu_c':[],'mh_m':[],'mh_c':[],'f3_m':[],'f3_c':[]} for s in ['versicolor','virginica']}
tgt={s:{'eu_m':[],'eu_c':[]} for s in ['versicolor','virginica']}
for sd in range(40):
    W,_=som_lab.train_som(Xz,seed=sd); mis=mm_of(W)
    for s in ['versicolor','virginica']:
        m=idx[s]; mm=mis[m]
        rec[s]['eu_m']+=list(dz[m][mm]); rec[s]['eu_c']+=list(dz[m][~mm])
        rec[s]['mh_m']+=list(mah[m][mm]);     rec[s]['mh_c']+=list(mah[m][~mm])
        rec[s]['f3_m'] +=list(Xz[m][mm,2]);   rec[s]['f3_c'] +=list(Xz[m][~mm,2])
        if sd<20: tgt[s]['eu_m']+=list(dz[m][mm]); tgt[s]['eu_c']+=list(dz[m][~mm])
print("== seeds 0-19 (per-seed, only seeds with >=1 mismatch) ==")
for s in ['versicolor','virginica']:
    a=np.array(rec[s]['eu_m']); b=np.array(rec[s]['eu_c'])
    print(f" {s} EU_z: n_mis={len(a)} diff={a.mean()-b.mean():+.4f} ({(a.mean()-b.mean())/b.std(ddof=1):+.2f} corSD)")
# per-seed versicolor with >=1 mismatch, seeds 0-39
ps_eu=[]; ps_mh=[]; ps_f3=[]
for sd in range(40):
    W,_=som_lab.train_som(Xz,seed=sd); mis=mm_of(W); m=idx['versicolor']; mm=mis[m]
    if mm.sum()>0:
        ps_eu.append(dz[m][mm].mean()-dz[m][~mm].mean()); ps_mh.append(mah[m][mm].mean()-mah[m][~mm].mean())
        ps_f3.append(Xz[m][mm,2].mean()-Xz[m][~mm,2].mean())
for nm,arr in [('EU_z',ps_eu),('Maha',ps_mh),('f3',ps_f3)]:
    a=np.array(arr); print(f" versicolor per-seed {nm}: n_seeds={len(a)} mean {a.mean():+.4f} sd {a.std(ddof=1):.4f} positive {int((a>0).sum())}/{len(a)}")
print("== seeds 0-39 pooled ==")
for s in ['versicolor','virginica']:
    for nm,k in [('EU_z','eu'),('Maha','mh'),('f3','f3')]:
        a=np.array(rec[s][k+'_m']); b=np.array(rec[s][k+'_c'])
        print(f" {s} {nm}: n_mis={len(a)} mis={a.mean():.4f} cor={b.mean():.4f} diff={a.mean()-b.mean():+.4f} ({(a.mean()-b.mean())/b.std(ddof=1):+.2f} corSD)")