import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
Ws = np.load("tmp/Ws.npy")            # (10 sigma, 10 seeds, 40, 4)
sig_ends = np.linspace(0.2, 3.0, 10)

# PCA of Xz (already zero-mean)
U, S, Vt = np.linalg.svd(Xz, full_matrices=False)
pc1, pc2 = Vt[0], Vt[1]

def canonical(W):
    p1 = W @ pc1; p2 = W @ pc2
    return np.lexsort((p2, p1))       # primary pc1, secondary pc2

def norm_vec(W):
    v = W.reshape(-1)
    return (v - v.mean()) / v.std()

def rms_pair(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

# precompute canonical normalized maps
canon = np.zeros_like(Ws)
perms = np.zeros((10, 10, 40), dtype=int)
for i in range(10):
    for j in range(10):
        pi = canonical(Ws[i, j])
        perms[i, j] = pi
        canon[i, j] = norm_vec(Ws[i, j][pi])

print("sigma | meanPairRMS  minRMS  maxRMS | modalPermCount (of 10)")
for i, s in enumerate(sig_ends):
    rs = [rms_pair(canon[i, a], canon[i, b]) for a in range(10) for b in range(a+1, 10)]
    uniq, counts = np.unique(perms[i], axis=0, return_counts=True)
    print("%.3f | %.4f  %.4f  %.4f | %d" % (s, np.mean(rs), np.min(rs), np.max(rs), counts.max()))

# reference: same but WITHOUT canonicalization (raw grid order)
print("\nno-canonicalization reference:")
for i, s in enumerate(sig_ends):
    rs = [rms_pair(norm_vec(Ws[i, a]), norm_vec(Ws[i, b])) for a in range(10) for b in range(a+1, 10)]
    print("%.3f | mean %.4f" % (s, np.mean(rs)))

# variant: canonical order by mean PC1 of BMU samples (unused nodes by their own weight PC1)
print("\nBMU-sample-mean ordering variant (unused nodes -> own weight PC1):")
for i, s in enumerate(sig_ends):
    rs = []
    for a in range(10):
        for b in range(a+1, 10):
            pa, pb = [], []
            for k in range(2):
                W = Ws[i, a if k == 0 else b]
                d2 = som_lab.distances(Xz, W)
                asg = d2.argmin(axis=1)
                pc1s = np.full(40, np.nan)
                for nd in np.unique(asg):
                    pc1s[nd] = pc1 @ Xz[asg == nd].mean(axis=0)
                miss = np.isnan(pc1s)
                pc1s[miss] = Ws[i, a if k == 0 else b][miss] @ pc1
                pa.append((pc1s, np.lexsort((pc1s,))))  # placeholder
            # proper: sort each map's nodes by its own pc1s
            def ord_of(W):
                d2 = som_lab.distances(Xz, W); asg = d2.argmin(axis=1)
                p = np.full(40, np.nan)
                for nd in np.unique(asg):
                    p[nd] = pc1 @ Xz[asg == nd].mean(axis=0)
                miss = np.isnan(p)
                p[miss] = W[miss] @ pc1
                return np.lexsort((p,))
            oa, ob = ord_of(Ws[i, a]), ord_of(Ws[i, b])
            rs.append(rms_pair(norm_vec(Ws[i, a][oa]), norm_vec(Ws[i, b][ob])))
    print("%.3f | mean %.4f" % (s, np.mean(rs)))