import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
te_d, te_n = [], []
for seed in range(20):
    Wd, _ = som_lab.train_som(Xz, init="data", seed=seed)
    Wn, _ = som_lab.train_som(Xz, init="normal", init_scale=0.05, seed=seed)
    te_d.append(som_lab.evaluate(Xz, Wd, y, 8, 5)["te"])
    te_n.append(som_lab.evaluate(Xz, Wn, y, 8, 5)["te"])
te_d = np.array(te_d); te_n = np.array(te_n)
print("seeds 0-9  identical per seed:", np.array_equal(te_d[:10], te_n[:10]))
print("seeds 10-19 identical per seed:", np.array_equal(te_d[10:], te_n[10:]))
print("seeds 10-19 TE data:", np.round(te_d[10:], 4).tolist())
print("seeds 10-19 TE normal:", np.round(te_n[10:], 4).tolist())
print(f"seeds 0-9: data mean={te_d[:10].mean():.4f} sd={te_d[:10].std(ddof=1):.4f} | "
      f"normal mean={te_n[:10].mean():.4f} sd={te_n[:10].std(ddof=1):.4f}")
print(f"seeds 0-19: data mean={te_d.mean():.4f} sd={te_d.std(ddof=1):.4f} | "
      f"normal mean={te_n.mean():.4f} sd={te_n.std(ddof=1):.4f}")
print("baseline seed42 TE = 0.0267; normal seeds0-9 mean < 0.0267?", te_n[:10].mean() < 0.0267)
# how many normal seeds 0-9 beat baseline 0.0267?
print("normal seeds 0-9 with TE < 0.0267:", int((te_n[:10] < 0.0267).sum()), "of 10")