import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
teb, tea = {}, {}
for s in range(1, 25):
    teb[s] = som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=s)[0], y, 8, 5)['te']
    tea[s] = som_lab.evaluate(Xz, som_lab.train_som(Xz, alpha=(0.7,0.01), seed=s)[0], y, 8, 5)['te']
b = np.array([teb[s] for s in teb]); a = np.array([tea[s] for s in tea])
d = a - b
print("24 seeds: mean TE 0.5 =", round(b.mean(),4), " 0.7 =", round(a.mean(),4))
print("mean diff =", round(d.mean(),4), " std of diff =", round(d.std(),4),
      " higher/equal/lower =", (d>0).sum(), (d==0).sum(), (d<0).sum())
# any 6-seed window where mean TE (0.7) exceeds 0.0267, and baseline same window?
seeds = sorted(teb)
best = []
for i in range(len(seeds)-5):
    w = seeds[i:i+6]
    bw = np.mean([teb[s] for s in w]); aw = np.mean([tea[s] for s in w])
    best.append((w[0], round(bw,4), round(aw,4), aw>0.0267))
print("6-seed windows (start, base mean, 0.7 mean, 0.7>0.0267):")
for r in best[:10]: print(r)
print("any window 0.7>0.0267:", any(r[3] for r in best), " any window base>0.0267:", any(r[1]>0.0267 for r in best))
print("max 6-seed mean TE, 0.7:", max(r[2] for r in best), " base:", max(r[1] for r in best))