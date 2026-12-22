from som_lab import load_iris, train_som, evaluate
import numpy as np
X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
res = evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: round(v,4) if isinstance(v,float) else v for k,v in res.items()})