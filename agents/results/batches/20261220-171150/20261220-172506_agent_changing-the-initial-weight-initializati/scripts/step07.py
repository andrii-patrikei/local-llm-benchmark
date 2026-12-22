import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
for seed in range(10):
    Wd, _ = som_lab.train_som(Xz, init="data", seed=seed)
    Wn, _ = som_lab.train_som(Xz, init="normal", init_scale=0.05, seed=seed)
    evd = som_lab.evaluate(Xz, Wd, y, 8, 5)
    evn = som_lab.evaluate(Xz, Wn, y, 8, 5)
    print(f"seed {seed}: W equal={np.array_equal(Wd,Wn)} max|dW|={np.abs(Wd-Wn).max():.2e} | "
          f"TE d={evd['te']:.6f} n={evn['te']:.6f} | QE d={evd['qe']:.6f} n={evn['qe']:.6f} | "
          f"purity d={evd['purity']:.4f} n={evn['purity']:.4f} | used d={evd['nodes_used']} n={evn['nodes_used']}")