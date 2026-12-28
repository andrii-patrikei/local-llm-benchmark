import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("shapes", X.shape, Xz.shape)
W, info = som_lab.train_som(Xz, seed=42)
print("baseline QE", som_lab.evaluate(Xz, W, y, 8, 5))
print("baseline TE", som_lab.evaluate(Xz, W, y, 8, 5))
seeds = np.arange(200)
Ws = som_lab.train_many(Xz, seeds)
print("Ws shape", Ws.shape)
res = som_lab.evaluate_many(Xz, Ws, y, 8, 5)
print("purity", float(np.mean(res['purity'])), "qe", float(np.mean(res['qe'])))
for i in range(200):
    W5 = Ws[i].copy()
    W5[:,3] = X[:,3]
    print("seed", i, "purity4", float(res['purity'][i]), "purity5", float(res['purity'][i,3]))
print("purity paired diff mean", float(np.mean(res['purity'][3:] - res['purity'])), "se", float(np.std(res['purity'][3:] - res['purity'], ddof=1)/np.sqrt(200)), "median", float(np.median(res['purity'][3:] - res['purity'])))
