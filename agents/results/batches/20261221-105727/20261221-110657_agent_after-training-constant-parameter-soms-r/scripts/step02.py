import som_lab, inspect, numpy as np
print(inspect.getsource(som_lab.initial_weights))
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print({k: res[k] for k in ("qe","te","nodes_used","nodes_total","purity")})