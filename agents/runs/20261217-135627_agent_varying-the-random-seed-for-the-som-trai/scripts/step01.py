import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()

# Baseline check (seed 42)
W, info = som_lab.train_som(Xz, rows=8, cols=5, steps=10000, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in res.items()})