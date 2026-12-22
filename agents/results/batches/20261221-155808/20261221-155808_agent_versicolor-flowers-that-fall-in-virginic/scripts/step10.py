import som_lab, numpy as np
X,Xz,y=som_lab.load_iris(); species=['setosa','versicolor','virginica']
idx={s:np.where(y==s)[0] for s in species}
cz={s:Xz[idx[s]].mean(0) for s in species}
def info(W):
    b=som_lab.node_species(Xz,W,y); maj=np.empty(150,dtype='<U10')
    for k in np.unique(b):
        c,_=np.unique(y[b==k],return_counts=True); maj[b==k]=y[b==k][np.argmax(c)]
    return b,maj,maj!=y
names=['sepal_len','sepal_wid','petal_len','petal_wid']
land={s:{} for s in ['versicolor','virginica']}
perseed={c:{s:[] for s in ['versicolor','virginica']} for c in (2,3)}
M={s:[] for s in ['versicolor','virginica']}; C={s:[] for s in ['versicolor','virginica']}
Sq={s:[] for s in ['versicolor','virginica']}; Sc={s:[] for s in ['versicolor','virginica']}
for sd in range(40):
    W,_=som_lab.train_som(Xz,seed=sd); b,maj,mis=info(W)
    for s in ['versicolor','virginica']:
        m=idx[s]; mm=mis[m]
        if not mm.any(): continue
        for c in (2,3): perseed[c][s].append(Xz[m][mm,c].mean()-Xz[m][~mm,c].mean())
        M[s]+=list(Xz[m][mm]); C[s]+=list(Xz[m][~mm])
        Sq[s]+=list((Xz[m][mm]-cz[s])**2); Sc[s]+=list((Xz[m][~mm]-cz[s])**2)
        for t in maj[m][mm]: land[s][t]=land[s].get(t,0)+1
for s in ['versicolor','virginica']:
    Mm=np.array(M[s]); Cc=np.array(C[s])
    print(f"\n{s}: n_mis={len(Mm)} n_cor={len(Cc)}")
    for c in (2,3):
        a=Mm[:,c]; b=Cc[:,c]; ps=np.array(perseed[c][s])
        print(f"  {names[c]} (col{c}) z: mis {a.mean():+.4f} (sd {a.std(ddof=1):.4f}) | cor {b.mean():+.4f} (sd {b.std(ddof=1):.4f}) | diff {a.mean()-b.mean():+.4f} = {(a.mean()-b.mean())/b.std(ddof=1):+.2f} corSD | per-seed {ps.mean():+.4f} sd {ps.std(ddof=1):.4f} pos {int((ps>0).sum())}/{len(ps)}")
    print("  mean squared dev (mis):", dict(zip(names,np.round(np.array(Sq[s]).mean(0),3))))
    print("  mean squared dev (cor):", dict(zip(names,np.round(np.array(Sc[s]).mean(0),3))))
print("\nmismatch landing (node majority species), 40 seeds:")
for s in ['versicolor','virginica']: print(" ", s, land[s])
print(" total mismatches (v+vi):", sum(sum(d.values()) for d in land.values()))