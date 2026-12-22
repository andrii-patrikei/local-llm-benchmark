import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
step_counts = [500,1000,2000,4000,6000,8000,10000,15000,20000]
seeds = list(range(12))
res = {}
for sc in step_counts:
    qes, tes = [], []
    for s in seeds:
        W, info = som_lab.train_som(Xz, steps=sc, seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        qes.append(ev['qe']); tes.append(ev['te'])
    qes = np.array(qes)
    res[sc] = qes
    print(sc, "QE mean %.4f min %.4f max %.4f ratio %.4f | TE mean %.4f" %
          (qes.mean(), qes.min(), qes.max(), (qes.max()-qes.min())/qes.mean(), np.mean(tes)))
# drops between consecutive scan points
print("\ndrops (ratio at prev - ratio at cur):")
for a,b in zip(step_counts[:-1], step_counts[1:]):
    ra = (res[a].max()-res[a].min())/res[a].mean()
    rb = (res[b].max()-res[b].min())/res[b].mean()
    print("%d -> %d : drop %.4f" % (a,b, ra-rb))