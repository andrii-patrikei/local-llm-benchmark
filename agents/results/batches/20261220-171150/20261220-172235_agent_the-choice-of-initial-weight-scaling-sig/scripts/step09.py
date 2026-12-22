import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
Wd, _ = som_lab.train_som(Xz, seed=1, init="data")
Wn, _ = som_lab.train_som(Xz, seed=1, init="normal")
bd = som_lab.node_species(Xz, Wd, y); bn = som_lab.node_species(Xz, Wn, y)
diff = bd != bn
print("samples with different BMU:", int(diff.sum()), "of 150")
dd = som_lab.distances(Xz, Wd); dn = som_lab.distances(Xz, Wn)
mind_d = dd.min(axis=1); mind_n = dn.min(axis=1)
print("max |mind_d - mind_n| per sample: %.2e" % np.abs(mind_d - mind_n).max())
# are the differing assignments ties?
for i in np.where(diff)[0][:5]:
    srt_d = np.sort(dd[i]); srt_n = np.sort(dn[i])
    print("sample", i, "bd", bd[i], "bn", bn[i], "top2 d2 data %.6f %.6f  normal %.6f %.6f" % (srt_d[0], srt_d[1], srt_n[0], srt_n[1]))