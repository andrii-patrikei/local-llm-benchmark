import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
keys = ["qe", "te", "purity", "nodes_used"]
all_same = True
for seed in range(10, 20):
    Wd, _ = som_lab.train_som(Xz, init="data", seed=seed)
    Wn, _ = som_lab.train_som(Xz, init="normal", init_scale=0.05, seed=seed)
    evd = som_lab.evaluate(Xz, Wd, y, 8, 5)
    evn = som_lab.evaluate(Xz, Wn, y, 8, 5)
    same = all(evd[k] == evn[k] for k in keys)
    all_same &= same
    print(f"seed {seed}: all 4 metrics equal={same} | QE d={evd['qe']:.6f} n={evn['qe']:.6f} "
          f"TE={evd['te']:.4f}/{evn['te']:.4f} purity={evd['purity']:.4f}/{evn['purity']:.4f} "
          f"used={evd['nodes_used']}/{evn['nodes_used']} W_equal={np.array_equal(Wd,Wn)}")
print("seeds 10-19: QE/TE/purity/nodes_used identical for both inits on every seed:", all_same)