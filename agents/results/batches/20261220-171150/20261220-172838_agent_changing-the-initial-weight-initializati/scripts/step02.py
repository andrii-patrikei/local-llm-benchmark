import numpy as np, som_lab
from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
r = evaluate(Xz, W, y, rows=8, cols=5)
print("baseline seed42:", {k: round(v,4) if isinstance(v,float) else v for k,v in r.items()})