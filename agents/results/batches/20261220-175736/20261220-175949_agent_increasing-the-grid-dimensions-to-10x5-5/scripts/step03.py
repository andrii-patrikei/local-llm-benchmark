import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
te8, te10 = [], []
for s in range(10, 20):
    W8, _ = som_lab.train_som(Xz, rows=8, cols=5, seed=s)
    W10, _ = som_lab.train_som(Xz, rows=10, cols=5, seed=s)
    te8.append(som_lab.evaluate(Xz, W8, y, 8, 5)["te"])
    te10.append(som_lab.evaluate(Xz, W10, y, 10, 5)["te"])
te8 = np.array(te8); te10 = np.array(te10)
d = te10 - te8
print("seeds 10-19:")
for s, a, b, dd in zip(range(10,20), te8, te10, d):
    print(f"  {s}: 8x5 {a:.4f}  10x5 {b:.4f}  diff {dd:+.4f}")
print(f"mean 8x5 {te8.mean():.4f}  mean 10x5 {te10.mean():.4f}  mean diff {d.mean():+.4f}  spread of diffs [{d.min():+.4f},{d.max():+.4f}]")
print(f"wins 10x5: {(d<0).sum()}, ties: {(d==0).sum()}, losses: {(d>0).sum()}")
# combined with seeds 0-9 for a 20-seed view (recompute quickly, cheap)
all8, all10 = [], []
for s in range(20):
    W8, _ = som_lab.train_som(Xz, rows=8, cols=5, seed=s)
    W10, _ = som_lab.train_som(Xz, rows=10, cols=5, seed=s)
    all8.append(som_lab.evaluate(Xz, W8, y, 8, 5)["te"])
    all10.append(som_lab.evaluate(Xz, W10, y, 10, 5)["te"])
all8 = np.array(all8); all10 = np.array(all10); dd = all10 - all8
print(f"20 seeds: mean 8x5 {all8.mean():.4f}, mean 10x5 {all10.mean():.4f}, mean diff {dd.mean():+.4f}")
print(f"wins 10x5: {(dd<0).sum()}, ties: {(dd==0).sum()}, losses: {(dd>0).sum()}")
print(f"10x5 mean TE over seeds 0-9 = {all10[:10].mean():.4f} vs seed-42 baseline 0.0267")