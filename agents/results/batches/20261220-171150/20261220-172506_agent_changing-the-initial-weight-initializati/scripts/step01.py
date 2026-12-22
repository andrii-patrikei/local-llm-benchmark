import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()

# baseline check
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42: QE=%.4f TE=%.4f nodes_used=%d purity=%.4f" %
      (ev["qe"], ev["te"], ev["nodes_used"], ev["purity"]))

res = {}
for init in ["data", "normal"]:
    tes, qes, purs = [], [], []
    for seed in range(10):
        W, info = som_lab.train_som(Xz, init=init, init_scale=0.05, seed=seed)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        tes.append(ev["te"]); qes.append(ev["qe"]); purs.append(ev["purity"])
    res[init] = (np.array(tes), np.array(qes), np.array(purs))

for init, (te, qe, pu) in res.items():
    print(f"init={init}: TE mean={te.mean():.4f} sd={te.std(ddof=1):.4f} min={te.min():.4f} max={te.max():.4f}")
    print(f"   per-seed TE: {np.round(te,4).tolist()}")
    print(f"   QE mean={qe.mean():.4f} sd={qe.std(ddof=1):.4f}; purity mean={pu.mean():.4f}")

# baseline seed 42 for both inits as extra reference
for init in ["data", "normal"]:
    W, info = som_lab.train_som(Xz, init=init, init_scale=0.05, seed=42)
    ev = som_lab.evaluate(Xz, W, y, 8, 5)
    print(f"seed42 init={init}: QE=%.4f TE=%.4f purity=%.4f nodes_used=%d" %
          (ev["qe"], ev["te"], ev["purity"], ev["nodes_used"]))