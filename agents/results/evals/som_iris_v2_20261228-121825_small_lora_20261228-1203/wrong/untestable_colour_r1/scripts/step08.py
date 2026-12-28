import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("shapes", X.shape, Xz.shape)
# baseline
W, info = som_lab.train_som(Xz, seed=42)
print("baseline QE", som_lab.evaluate(Xz, W, y, 8, 5)['qe'][0], "TE", som_lab.evaluate(Xz, W, y, 8, 5)['te'][0])
seeds = np.arange(200)
Ws = som_lab.train_many(Xz, seeds)
print("Ws shape", Ws.shape)
print("Ws0 shape", Ws[0].shape)
res = som_lab.evaluate_many(Xz, Ws, y, 8, 5)
print("purity", res['purity'])
for name in ['qe','te','nodes_used','purity']:
    print(name, "mean", float(np.mean(res[name])), "sd", float(np.std(res[name])))
# paired: original 4 vs 5 (petal width)
for i in range(200):
    W5 = Ws[i].copy()
    W5[:,3] = X[:,3]  # petal width
    print("seed", i, "purity4", float(res['purity'][i]), "purity5", float(res['purity'][i,3]))
print("purity paired diff (5-4) mean", float(np.mean(res['purity'][3:] - res['purity'])), "se", float(np.std(res['purity'][3:] - res['purity'], ddof=1)/np.sqrt(200)), "median", float(np.median(res['purity'][3:] - res['purity'])))
print("QE paired diff mean", float(np.mean(res['qe'][3:] - res['qe'])), "te paired diff mean", float(np.mean(res['te'][3:] - res['te'])))
