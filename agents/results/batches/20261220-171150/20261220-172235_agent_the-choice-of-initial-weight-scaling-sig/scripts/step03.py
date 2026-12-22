import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
for s in [1, 2]:
    Wd, id_ = som_lab.train_som(Xz, seed=s, init="data")
    Wn, in_ = som_lab.train_som(Xz, seed=s, init="normal")
    print("seed", s, "W0 data vs normal equal?", np.array_equal(id_['W0'], in_['W0']),
          "| W equal?", np.array_equal(Wd, Wn),
          "| max |Wd-Wn| %.4f" % np.abs(Wd - Wn).max())
    # check nodes used detail
    evd = som_lab.evaluate(Xz, Wd, y, 8, 5); evn = som_lab.evaluate(Xz, Wn, y, 8, 5)
    print("   nodes_used data %d normal %d; node counts data:", end=" ")
    bmu_d = som_lab.node_species(Xz, Wd, y); print(np.bincount(bmu_d, minlength=40).tolist())
    bmu_n = som_lab.node_species(Xz, Wn, y); print("   node counts normal:", np.bincount(bmu_n, minlength=40).tolist())