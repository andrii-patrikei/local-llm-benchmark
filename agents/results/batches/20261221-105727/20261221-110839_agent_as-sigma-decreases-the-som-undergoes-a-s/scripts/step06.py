import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
sig_ends = np.linspace(0.2, 3.0, 10)
U, S, Vt = np.linalg.svd(Xz, full_matrices=False)
pc1, pc2 = Vt[0], Vt[1]
def canon(W): return np.lexsort((W @ pc2, W @ pc1))
def rms(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def z(W):
    v = W.reshape(-1); return (v - v.mean()) / v.std()

WsP = np.zeros((10, 10, 40, 4))
for i, s in enumerate(sig_ends):
    for j, sd in enumerate(range(10)):
        W, _ = som_lab.train_som(Xz, steps=10000, alpha=(0.01, 0.01),
                                 sigma=(3.0, float(s)), seed=sd, init="pca")
        WsP[i, j] = W
print("init='pca' (identical start for all seeds), seeds 0-9:")
print("sigma | meanPairRMS  minRMS | modalPermCount")
for i, s in enumerate(sig_ends):
    ps = [canon(WsP[i, j]) for j in range(10)]
    rs = [rms(z(WsP[i, a][ps[a]]), z(WsP[i, b][ps[b]])) for a in range(10) for b in range(a + 1, 10)]
    uniq, counts = np.unique(np.array(ps), axis=0, return_counts=True)
    print("%.3f | %.4f  %.4f | %d" % (s, np.mean(rs), np.min(rs), counts.max()))

# also: how different are init='pca' maps from init='data' maps at same seed/sigma?
WsD = np.load("tmp/Ws.npy")
for i in [0, 2, 4]:
    d = np.mean([np.abs(WsP[i, j] - WsD[i, j]).max() for j in range(10)])
    print("s=%.3f: mean over seeds of max|pca-data| = %.2f" % (sig_ends[i], d))