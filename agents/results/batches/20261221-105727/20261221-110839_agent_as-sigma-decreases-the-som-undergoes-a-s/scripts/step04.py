import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
Ws = np.load("tmp/Ws.npy")
sig_ends = np.linspace(0.2, 3.0, 10)
U, S, Vt = np.linalg.svd(Xz, full_matrices=False)
pc1, pc2 = Vt[0], Vt[1]

def canonical(W):
    return np.lexsort((W @ pc2, W @ pc1))

def norm_vec(W):
    v = np.asarray(W).reshape(-1)
    return (v - v.mean()) / v.std()

def rms_pair(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

canon = [[None]*10 for _ in range(10)]
perms = np.zeros((10, 10, 40), dtype=int)
for i in range(10):
    for j in range(10):
        pi = canonical(Ws[i, j])
        perms[i, j] = pi
        canon[i][j] = norm_vec(Ws[i, j][pi])

print("sigma | meanPairRMS  minRMS  maxRMS | modalPermCount (of 10)")
for i, s in enumerate(sig_ends):
    rs = [rms_pair(canon[i][a], canon[i][b]) for a in range(10) for b in range(a+1, 10)]
    uniq, counts = np.unique(perms[i], axis=0, return_counts=True)
    print("%.3f | %.4f  %.4f  %.4f | %d" % (s, np.mean(rs), np.min(rs), np.max(rs), counts.max()))

print("\nno-canonicalization reference (raw grid order):")
for i, s in enumerate(sig_ends):
    rs = [rms_pair(norm_vec(Ws[i, a]), norm_vec(Ws[i, b])) for a in range(10) for b in range(a+1, 10)]
    print("%.3f | mean %.4f" % (s, np.mean(rs)))

def bmu_order(W):
    asg = som_lab.node_species(Xz, W, y)
    p = np.full(40, np.nan)
    for nd in np.unique(asg):
        p[nd] = pc1 @ Xz[asg == nd].mean(axis=0)
    miss = np.isnan(p)
    p[miss] = W[miss] @ pc1
    return np.lexsort((p,))

print("\nBMU-sample-mean ordering variant:")
for i, s in enumerate(sig_ends):
    rs = [rms_pair(norm_vec(Ws[i, a][bmu_order(Ws[i, a])]),
                   norm_vec(Ws[i, b][bmu_order(Ws[i, b])]))
          for a in range(10) for b in range(a+1, 10)]
    print("%.3f | mean %.4f" % (s, np.mean(rs)))