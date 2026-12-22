import som_lab, numpy as np, inspect
print("train_som defaults:", inspect.signature(som_lab.train_som))
X,Xz,y=som_lab.load_iris(); species=['setosa','versicolor','virginica']
idx={s:np.where(y==s)[0] for s in species}
cz={s:Xz[idx[s]].mean(0) for s in species}
dz=np.sqrt(((Xz-np.array([cz[s] for s in y]))**2).sum(1))
def info(W):
    b=som_lab.node_species(Xz,W,y); maj=np.empty(150,dtype='<U10')
    for k in np.unique(b):
        c,_=np.unique(y[b==k],return_counts=True); maj[b==k]=y[b==k][np.argmax(c)]
    return b,maj,maj!=y
pw=2; pwid=3   # hypothesis "feature 3 (petal width)" -> 0-based column 3
land={s:{} for s in ['versicolor','virginica']}
perseed={'pw':{s:[] for s in ['versicolor','virginica']}, 'pl':{s:[] for s in ['versicolor','virginica']}}
acc={s:{'m':[], 'c':[]} for s in ['versicolor','virginica']}
for sd in range(40):
    W,_=som_lab.train_som(Xz,seed=sd)
    b,maj,mis=info(W)
    for s in ['versicolor','virginica']:
        m=idx[s]; mm=mis[m]
        for j,lab in [(pwid,'pw'),(pw,'pl')]:
            if mm.any(): perseed[lab][s].append(Xz[m][mm,j].mean()-Xz[m][~mm,j].mean())
        acc[s]['m']+=list(Xz[m][mm]); acc[s]['c']+=list(Xz[m][~mm])
        for t in maj[m][mm]: land[s][t]=land[s].get(t,0)+1
print("\n== petal WIDTH (column 3), z-scored, 40 seeds pooled ==")
for s in ['versicolor','virginica']:
    a=acc[s]['m'][:,pwid]; b=acc[s]['c'][:,pwid]
    ps=np.array(perseed['pw'][s])
    print(f" {s}: n_mis={len(a)} mis {a.mean():+.4f} (sd {a.std(ddof=1):.4f}) | cor {b.mean():+.4f} (sd {b.std(ddof=1):.4f}) | diff {a.mean()-b.mean():+.4f} ({(a.mean()-b.mean())/b.std(ddof=1):+.2f} corSD) | per-seed mean {ps.mean():+.4f} sd {ps.std(ddof=1):.4f} positive {int((ps>0).sum())}/{len(ps)}")
print("== petal LENGTH (column 2), for reference ==")
for s in ['versicolor','virginica']:
    a=acc[s]['m'][:,pw]; b=acc[s]['c'][:,pw]
    ps=np.array(perseed['pl'][s])
    print(f" {s}: mis {a.mean():+.4f} | cor {b.mean():+.4f} | diff {a.mean()-b.mean():+.4f} | per-seed positive {int((ps>0).sum())}/{len(ps)}")
print("\n== where mismatches land (node majority species), 40 seeds ==")
for s in ['versicolor','virginica']:
    print(f" mismatched {s}:", land[s])
print("total mismatches 40 seeds:", sum(sum(d.values()) for d in land.values()))