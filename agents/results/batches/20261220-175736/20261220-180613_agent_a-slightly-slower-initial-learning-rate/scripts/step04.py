import som_lab, inspect, numpy as np
print("train_som signature:", inspect.signature(som_lab.train_som))
# defaults actually used by my runs (only alpha and seed were passed):
a0, s0 = som_lab.schedule(0, 10000, (0.5, 0.01), (3.0, 0.5))
a1, s1 = som_lab.schedule(9999, 10000, (0.5, 0.01), (3.0, 0.5))
print(f"baseline schedule: step0 alpha={a0:.3f} sigma={s0:.3f}; step9999 alpha={a1:.4f} sigma={s1:.4f}")
X, Xz, y = som_lab.load_iris()
W0 = som_lab.initial_weights(Xz, 8, 5, "data", 42, 0.05)
print("init='data' W0 rows are data rows:", np.isin(np.round(W0,6), np.round(Xz,6)).all())
# re-run baseline with explicit defaults spelled out, and alpha=0.3 run, same script
Wb, _ = som_lab.train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01), sigma=(3.0,0.5), seed=42, init="data")
Wa, _ = som_lab.train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.3,0.01), sigma=(3.0,0.5), seed=42, init="data")
eb = som_lab.evaluate(Xz, Wb, y, 8, 5); ea = som_lab.evaluate(Xz, Wa, y, 8, 5)
print("alpha=0.5 seed42:", {k: round(v,4) if isinstance(v,float) else v for k,v in eb.items()})
print("alpha=0.3 seed42:", {k: round(v,4) if isinstance(v,float) else v for k,v in ea.items()})