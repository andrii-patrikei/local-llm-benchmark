import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

# sanity: stage2 sample order == stage1 sample order (same seed, array init)
W1, i1 = som_lab.train_som(Xz, steps=5000, alpha=(0.5,0.05), sigma=(3.0,0.5), seed=7)
W2, i2 = som_lab.train_som(Xz, steps=5000, alpha=(0.001,0.001), sigma=(0.5,0.5), seed=7, init=W1)
print("sample order identical:", np.array_equal(i1["sample_idx"], i2["sample_idx"]))

def two_stage(seed):
    W1, _ = som_lab.train_som(Xz, steps=5000, alpha=(0.5,0.05), sigma=(3.0,0.5), seed=seed)
    W2, _ = som_lab.train_som(Xz, steps=5000, alpha=(0.001,0.001), sigma=(0.5,0.5), seed=seed, init=W1)
    return som_lab.evaluate(Xz, W2, y, 8, 5), som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=seed)[0], y, 8, 5)

seeds = list(range(100,120))
ts = [two_stage(s) for s in seeds]
te_ts = np.array([t[0]["te"] for t in ts]); qe_ts = np.array([t[0]["qe"] for t in ts])
te_bl = np.array([t[1]["te"] for t in ts]); qe_bl = np.array([t[1]["qe"] for t in ts])
print("batch2 (seeds 100-119): two-stage mean TE %.4f, mean QE %.4f" % (te_ts.mean(), qe_ts.mean()))
print("batch2 baseline: mean TE %.4f, mean QE %.4f" % (te_bl.mean(), qe_bl.mean()))
print("two-stage TE better in %d/20, QE lower in %d/20" % ((te_ts<te_bl).sum(), (qe_ts<qe_bl).sum()))
print("batch2 seeds meeting TE<=0.012 & QE<=0.39:", sum(1 for a,b in ts if a["te"]<=0.012 and a["qe"]<=0.39))