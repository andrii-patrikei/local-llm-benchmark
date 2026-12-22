import numpy as np, som_lab, time
X, Xz, y = som_lab.load_iris()
settings = {"(3.0,0.5)": (3.0,0.5), "(3.0,1.0)": (3.0,1.0), "(1.0,1.0)": (1.0,1.0)}
seeds = range(20)
res = {k: {"qe": [], "te": [], "nodes": [], "purity": []} for k in settings}
t0 = time.time()
for k, sig in settings.items():
    for s in seeds:
        W, info = som_lab.train_som(Xz, sigma=sig, seed=s)
        r = som_lab.evaluate(Xz, W, y, 8, 5)
        res[k]["qe"].append(r["qe"]); res[k]["te"].append(r["te"])
        res[k]["nodes"].append(r["nodes_used"]); res[k]["purity"].append(r["purity"])
print("time", round(time.time()-t0,1), "s")
for k in settings:
    qe = np.array(res[k]["qe"]); te = np.array(res[k]["te"])
    print(k, "meanQE %.4f  meanTE %.4f  TE range [%.4f, %.4f]  nTE<=0.01: %d/20  meanNodes %.1f  meanPurity %.4f"
          % (qe.mean(), te.mean(), te.min(), te.max(), (te<=0.01).sum(), np.mean(res[k]["nodes"]), np.mean(res[k]["purity"])))
# per-seed paired comparison vs baseline setting
for a, b in [("(3.0,1.0)","(3.0,0.5)"), ("(1.0,1.0)","(3.0,0.5)"), ("(1.0,1.0)","(3.0,1.0)")]:
    dte = np.array(res[b]["te"]) - np.array(res[a]["te"])
    dqe = np.array(res[a]["qe"]) - np.array(res[b]["qe"])
    print(a, "vs", b, ": dTE mean %.4f (sd %.4f), dQE mean %.4f (sd %.4f); TE better in %d/20, QE better in %d/20"
          % (dte.mean(), dte.std(), dqe.mean(), dqe.std(), (dte>0).sum(), (dqe>0).sum()))