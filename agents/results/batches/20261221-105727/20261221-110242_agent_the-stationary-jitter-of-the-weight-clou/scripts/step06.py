import inspect, numpy as np, som_lab
sig = inspect.signature(som_lab.train_som)
print("train_som defaults:", {k: v.default for k, v in sig.parameters.items()})
X, Xz, y = som_lab.load_iris()
W_explicit, _ = som_lab.train_som(Xz, steps=10000, seed=0)
W_cached = np.load('tmp/base_0.npy')
print("cached seed-0 baseline == explicit steps=10000 run:", np.array_equal(W_explicit, W_cached))