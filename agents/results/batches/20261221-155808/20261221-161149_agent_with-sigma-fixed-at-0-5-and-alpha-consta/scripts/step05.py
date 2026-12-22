import numpy as np, som_lab, os
from som_lab import load_iris, train_som, evaluate
os.makedirs("tmp", exist_ok=True)
X, Xz, y = load_iris()
alphas = [0.001, 0.003, 0.01, 0.03]
seeds = list(range(10))
res = {"rms": [], "qe": [], "te": []}
for a in alphas:
    for sd in seeds:
        Wf, _ = train_som(Xz, steps=10000, alpha=(a,a), sigma=(0.2,0.2), seed=sd)
        W8, _ = train_som(Xz, steps=8000, alpha=(a,a), sigma=(0.2,0.2), seed=sd)
        rms = float(np.sqrt(((Wf-W8)**2).mean()))
        m = evaluate(Xz, Wf, y, 8, 5)
        res["rms"].append(rms); res["qe"].append(m["qe"]); res["te"].append(m["te"])
np.savez("tmp/s02_a.npz", alphas=alphas, seeds=seeds, **{k:np.array(v) for k,v in res.items()})
for a in alphas:
    i = alphas.index(a)
    r = np.array(res["rms"])[i*10:(i+1)*10]
    q = np.array(res["qe"])[i*10:(i+1)*10]
    t = np.array(res["te"])[i*10:(i+1)*10]
    print(f"a={a}: rms mean={r.mean():.5f} range=({r.min():.5f},{r.max():.5f})  QE mean={q.mean():.4f}  TE mean={t.mean():.4f}")