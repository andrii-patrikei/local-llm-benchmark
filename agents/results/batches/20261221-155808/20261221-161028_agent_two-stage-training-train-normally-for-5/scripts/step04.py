import numpy as np, som_lab, time
X, Xz, y = som_lab.load_iris()

def two_stage(seed):
    W1, _ = som_lab.train_som(Xz, steps=5000, alpha=(0.5,0.05), sigma=(3.0,0.5),
                              seed=seed, init="data")
    W2, _ = som_lab.train_som(Xz, steps=5000, alpha=(0.001,0.001), sigma=(0.5,0.5),
                              seed=seed, init=W1)
    return som_lab.evaluate(Xz, W2, y, 8, 5)

t0=time.time()
seeds = list(range(20))
res = {}
for s in seeds:
    ts = two_stage(s)
    bl = som_lab.evaluate(Xz, *som_lab.train_som(Xz, seed=s)[:1], y, 8, 5) if False else None
    # baseline single schedule default
    Wb, _ = som_lab.train_som(Xz, seed=s)
    bl = som_lab.evaluate(Xz, Wb, y, 8, 5)
    res[s] = (ts, bl)

te_ts = np.array([res[s][0]["te"] for s in seeds])
qe_ts = np.array([res[s][0]["qe"] for s in seeds])
te_bl = np.array([res[s][1]["te"] for s in seeds])
qe_bl = np.array([res[s][1]["qe"] for s in seeds])
pu_ts = np.array([res[s][0]["purity"] for s in seeds])
nu_ts = np.array([res[s][0]["nodes_used"] for s in seeds])

print("time %.1fs" % (time.time()-t0))
print("two-stage: mean TE %.4f (sd %.4f), mean QE %.4f (sd %.4f)" % (te_ts.mean(), te_ts.std(ddof=1), qe_ts.mean(), qe_ts.std(ddof=1)))
print("baseline same seeds: mean TE %.4f, mean QE %.4f" % (te_bl.mean(), qe_bl.mean()))
print("paired diff TE (ts-bl): mean %.4f, better in %d/20" % ((te_ts-te_bl).mean(), (te_ts<te_bl).sum()))
print("paired diff QE (ts-bl): mean %.4f, lower in %d/20" % ((qe_ts-qe_bl).mean(), (qe_ts<qe_bl).sum()))
print("per-seed TE ts:", np.round(te_ts,4))
print("per-seed QE ts:", np.round(qe_ts,4))
print("pred TE<=0.012:", te_ts.mean()<=0.012, " pred QE<=0.39:", qe_ts.mean()<=0.39)
print("wrong if TE>0.015:", te_ts.mean()>0.015, " QE>0.42:", qe_ts.mean()>0.42)
print("seeds with TE<=0.012 AND QE<=0.39:", sum(1 for s in seeds if res[s][0]["te"]<=0.012 and res[s][0]["qe"]<=0.39))
print("two-stage purity mean %.4f, nodes_used mean %.1f" % (pu_ts.mean(), nu_ts.mean()))