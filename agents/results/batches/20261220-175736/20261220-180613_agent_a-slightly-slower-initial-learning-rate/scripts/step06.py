import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
Wb, _ = som_lab.train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01), sigma=(3.0,0.5), seed=42, init="data")
Wa, _ = som_lab.train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.3,0.01), sigma=(3.0,0.5), seed=42, init="data")
eb = som_lab.evaluate(Xz, Wb, y, 8, 5); ea = som_lab.evaluate(Xz, Wa, y, 8, 5)
print("alpha=0.5 seed42 (baseline):", {k: round(v,4) if isinstance(v,float) else v for k,v in eb.items()})
print("alpha=0.3 seed42:", {k: round(v,4) if isinstance(v,float) else v for k,v in ea.items()})