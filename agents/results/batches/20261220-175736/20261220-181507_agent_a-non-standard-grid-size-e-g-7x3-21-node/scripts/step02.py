import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

def run(rows, cols, seeds):
    out = []
    for s in seeds:
        W, _ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=s)
        ev = som_lab.evaluate(Xz, W, y, rows, cols)
        out.append((s, ev["nodes_used"], ev["qe"], ev["te"], ev["purity"]))
    return out

seeds10 = list(range(10))
seeds20 = list(range(20))

r73 = run(7, 3, seeds20)
r85 = run(8, 5, seeds20)

def summ(r, total, label):
    nu = np.array([x[1] for x in r])
    print(f"{label}: nodes_used/total mean={nu.mean():.2f} util mean={nu.mean()/total:.3f}")
    print("  per-seed nodes_used:", list(nu.astype(int)))
    print("  QE mean=%.4f  TE mean=%.4f  purity mean=%.4f" % (
        np.mean([x[2] for x in r]), np.mean([x[3] for x in r]), np.mean([x[4] for x in r])))

summ(r73[:10], 21, "7x3 seeds0-9")
summ(r73, 21, "7x3 seeds0-19")
summ(r85[:10], 40, "8x5 seeds0-9")
summ(r85, 40, "8x5 seeds0-19")

# paired comparison on the same 20 seeds
nu73 = np.array([x[1] for x in r73], float); nu85 = np.array([x[1] for x in r85], float)
u73, u85 = nu73/21, nu85/40
d = u73 - u85
print("paired util diff (7x3 - 8x5): mean=%.3f std=%.3f min=%.3f max=%.3f, #7x3 higher=%d/20" % (
    d.mean(), d.std(), d.min(), d.max(), (d>0).sum()))
print("threshold check seeds0-9: 7x3 util mean=%.3f > 0.70? %s ; 0.70*21=%.1f, mean nodes=%.2f" % (
    u73[:10].mean(), u73[:10].mean() > 0.70, 0.70*21, nu73[:10].mean()))