import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

def run(seed, alpha):
    W, info = som_lab.train_som(Xz, alpha=alpha, seed=seed)
    r = som_lab.evaluate(Xz, W, y, 8, 5)
    return r['qe'], r['te'], r['nodes_used'], r['purity']

seeds = list(range(20))
base = [run(s, (0.5, 0.01)) for s in seeds]
high = [run(s, (0.7, 0.01)) for s in seeds]

for n in (6, 20):
    bt = [b[1] for b in base[:n]]; ht = [h[1] for h in high[:n]]
    d = np.array(ht) - np.array(bt)
    print(f"n={n} seeds: baseline mean TE {np.mean(bt):.4f}, alpha0.7 mean TE {np.mean(ht):.4f}, "
          f"mean diff {d.mean():.4f}, sd {d.std(ddof=1):.4f}, wins(0.7>base) {int((d>0).sum())}/{n}, ties {int((d==0).sum())}")
    bq = [b[0] for b in base[:n]]; hq = [h[0] for h in high[:n]]
    print(f"        QE: baseline {np.mean(bq):.4f}, alpha0.7 {np.mean(hq):.4f}")

print("seed 0-5 detail (qe,te,nodes,purity) base vs high:")
for i in range(6):
    print(f" seed {seeds[i]}: base {tuple(round(v,4) for v in base[i])} | high {tuple(round(v,4) for v in high[i])}")
print("TE arrays 20 seeds base:", [round(b[1],4) for b in base])
print("TE arrays 20 seeds high:", [round(h[1],4) for h in high])
print("nodes_used mean base/high (20 seeds):", round(np.mean([b[2] for b in base]),2), round(np.mean([h[2] for h in high]),2))
print("purity mean base/high (20 seeds):", round(np.mean([b[3] for b in base]),4), round(np.mean([h[3] for h in high]),4))