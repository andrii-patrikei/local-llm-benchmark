import os, time, numpy as np, som_lab
os.makedirs("tmp", exist_ok=True)
X, Xz, y = som_lab.load_iris()
sig_ends = np.linspace(0.2, 3.0, 10)
seeds = list(range(10))
Ws = np.zeros((10, 10, 40, 4))
t0 = time.time()
for i, s in enumerate(sig_ends):
    for j, sd in enumerate(seeds):
        W, _ = som_lab.train_som(Xz, steps=10000, alpha=(0.01, 0.01),
                                 sigma=(3.0, float(s)), seed=sd, init="data")
        Ws[i, j] = W
np.save("tmp/Ws.npy", Ws)
print("trained in %.1f s" % (time.time() - t0))
# quick QE/TE summary per sigma
for i, s in enumerate(sig_ends):
    qes, tes = [], []
    for j in range(10):
        ev = som_lab.evaluate(Xz, Ws[i, j], y, 8, 5)
        qes.append(ev["qe"]); tes.append(ev["te"])
    print("s_end=%.3f  QE mean %.4f  TE mean %.4f" % (s, np.mean(qes), np.mean(tes)))