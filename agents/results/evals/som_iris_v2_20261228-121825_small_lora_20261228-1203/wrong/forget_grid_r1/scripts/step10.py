import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("Xz", Xz.shape)
seeds = list(range(10000))
print("seeds", seeds[:10], "len", len(seeds))
def f(s):
    print("seed", s, "alpha", (0.013,0.013), "sigma", (1.0,1.0))
    W, info = som_lab.train_som(Xz, seed=int(s), alpha=(0.013,0.013), sigma=(1.0,1.0), steps=2000)
    print("info", info)
    return W
res = np.stack(list(som_lab.pool.map(f, seeds)))
print("res shape", res.shape, "res[0] == res[0] ", np.array_equal(res[0], res[0]))
