import som_lab, numpy as np
X,Xz,y=som_lab.load_iris(); species=['setosa','versicolor','virginica']
idx={s:np.where(y==s)[0] for s in species}
cz={s:Xz[idx[s]].mean(0) for s in species}
def info(W):
    b=som_lab.node_species(Xz,W,y); maj=np.empty(150,dtype='<U10')
    for k in np.unique(b):
        c,_=np.unique(y[b==k],return_counts=True); maj[b==k]=y[b==k][np.argmax(c)]
    return b,maj,maj!=y
land={s:{} for s in ['versicolor','virginica']}
perseed={c:{s:[] for s in ['versicolor','virginica']} for c in (2,3)}
acc={s:{'m':[], 'c':[]} for s in ['versicolor','virginica']}
sq={s:{'m':[], 'c':[]} for s in ['versicolor','virginica']}
for sd in range(40):
    W,_=som_lab.train_som(Xz,seed=sd); b,maj,mis=info(W)
    for s in ['versicolor','virginica']:
        m=idx[s]; mm=mis[m]
        for c in (2,3):
            if mm.any(): perseed[c][s].append(Xz[m][mm,c].mean()-Xz[m][~mm,c].mean())
        acc[s]['m']+=list(Xz[m][mm]); acc[s]['c']+=list(Xz[m][~mm])
        sq[s]['m']+=list(((Xz[m][mm]-cz[s])**2).mean(0)); sq[s]['c']+=list(((Xz[m][~mm]-cz[s])**2).mean(0))
        for t in maj[m][mm]: land[s][t]=land[s].get(t,0)+1
names=['sepal_len','sepal_wid','petal_len','petal_wid']
for s in ['versicolor','virginica']:
    M=np.array(acc[s]['m']); C=np.array(acc[s]['c'])
    print(f"\n{s}: n_mis={len(M)} n_cor={len(C)}")
    for c in (2,3):
        a=M[:,c]; b=C[:,c]; ps=np.array(perseed[c][s])
        print(f"  {names[c]} (col {c}) z: mis {a.mean():+.4f} sd {a.std(ddof=1):.4f} | cor {b.mean():+.4f} sd {b.std(ddof=1):.4f} | diff {a.mean()-b.mean():+.4f} = {(a.mean()-b.mean())/b.std(ddof=1):+.2f} corSD | per-seed mean {ps.mean():+.4f} sd {ps.std(ddof=1):.4f} pos {int((ps>0).sum())}/{len(ps)}")
    SM=np.array(sq[s]['m']).mean(0); SC=np.array(sq[s]['c']).mean(0)
    print("  mean squared deviation per feature:", dict(zip(names,np.round(SM,3))))
    print("                                 correct:", dict(zip(names,np.round(SC,3))))
print("\nmismatch landing (node majority species), 40 seeds:")
for s in ['versicolor','virginica']: print(" ", s, land[s])
print(" total:", sum(sum(d.values()) for d in land.values()))