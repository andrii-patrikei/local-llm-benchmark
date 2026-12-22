import numpy as np
import som_lab

X, Xz, y = som_lab.load_iris()

# 1) Baseline reproduction, seed 42 defaults
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42: QE=%.4f TE=%.4f nodes_used=%d purity=%.4f"
      % (ev["qe"], ev["te"], ev["nodes_used"], ev["purity"]))

# 2) seeds 0-9, init 'data' vs 'normal', same everything else
te_d, te_n, qe_d, qe_n = [], [], [], []
ident_w = []
for s in range(10):
    Wd, idd = som_lab.train_som(Xz, seed=s, init="data")
    Wn, inn = som_lab.train_som(Xz, seed=s, init="normal")
    ed = som_lab.evaluate(Xz, Wd, y, 8, 5)
    en = som_lab.evaluate(Xz, Wn, y, 8, 5)
    ident_w.append(np.array_equal(Wd, Wn))
    te_d.append(ed["te"]); te_n.append(en["te"])
    qe_d.append(ed["qe"]); qe_n.append(en["qe"])
    print("seed %d: TE data=%.4f normal=%.4f | QE data=%.4f normal=%.4f | W identical=%s"
          % (s, ed["te"], en["te"], ed["qe"], en["qe"], ident_w[-1]))

te_d = np.array(te_d); te_n = np.array(te_n)
print("mean TE data=%.4f  normal=%.4f  diff=%.4f" % (te_d.mean(), te_n.mean(), (te_n-te_d).mean()))
print("mean QE data=%.4f  normal=%.4f" % (np.mean(qe_d), np.mean(qe_n)))
print("max |TE_n - TE_d| = %.2e ; all weights identical: %s" % (np.abs(te_n-te_d).max(), all(ident_w)))
print("TE range data: %.4f..%.4f ; normal: %.4f..%.4f" % (te_d.min(), te_d.max(), te_n.min(), te_n.max()))
print("count seeds where normal TE < data TE:", int((te_n < te_d).sum()), " equal:", int((te_n == te_d).sum()))