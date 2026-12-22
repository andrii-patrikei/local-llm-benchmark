import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
Ws = np.load("tmp/Ws.npy")
sig_ends = np.linspace(0.2, 3.0, 10)
U, S, Vt = np.linalg.svd(Xz, full_matrices=False)
pc1 = Vt[0]

# --- Frobenius-normalized variant on the same 100 maps
def frob(W):
    v = W.reshape(-1); return v / np.linalg.norm(v)
def rms(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def canon(W): return np.lexsort((W @ Vt[1], W @ pc1))
print("sigma | Frobenius-normalized meanPairRMS")
for i, s in enumerate(sig_ends):
    rs = [rms(frob(Ws[i, a][canon(Ws[i, a])]), frob(Ws[i, b][canon(Ws[i, b])]))
          for a in range(10) for b in range(a + 1, 10)]
    print("%.3f | %.4f" % (s, np.mean(rs)))

# --- second seed range 10-19 at the five lowest sigma ends
seeds2 = list(range(10, 20))
sub = [0, 1, 2, 3, 4]
Ws2 = np.zeros((5, 10, 40, 4))
for ii, i in enumerate(sub):
    for j, sd in enumerate(seeds2):
        W, _ = som_lab.train_som(Xz, steps=10000, alpha=(0.01, 0.01),
                                 sigma=(3.0, float(sig_ends[i])), seed=sd, init="data")
        Ws2[ii, j] = W
print("\nseeds 10-19, z-score normalized canonical RMS:")
for ii, i in enumerate(sub):
    rs = []
    perms = [canon(Ws2[ii, j]) for j in range(10)]
    for a in range(10):
        for b in range(a + 1, 10):
            va = Ws2[ii, a][perms[a]]; va = (va.reshape(-1) - va.reshape(-1).mean()) / va.reshape(-1).std()
            vb = Ws2[ii, b][perms[b]]; vb = (vb.reshape(-1) - vb.reshape(-1).mean()) / vb.reshape(-1).std()
            rs.append(rms(va, vb))
    uniq, counts = np.unique(np.array(perms), axis=0, return_counts=True)
    print("%.3f | mean %.4f | modalPerm %d/10" % (sig_ends[i], np.mean(rs), counts.max()))

# --- Kendall tau between canonical permutations (seeds 0-9), z-variant
def kendall(p, q):
    n = len(p); inv = 0
    rank = {v: i for i, v in enumerate(q)}
    pr = [rank[v] for v in p]
    for a in range(n):
        for b in range(a + 1, n):
            if pr[a] > pr[b]: inv += 1
    return 1 - 2 * inv / (n * (n - 1))
print("\nmean Kendall tau between canonical orderings (seeds 0-9):")
for i, s in enumerate(sig_ends):
    ps = [canon(Ws[i, j]) for j in range(10)]
    ts = [kendall(ps[a], ps[b]) for a in range(10) for b in range(a + 1, 10)]
    print("%.3f | %.3f | pairs with tau==1: %d" % (s, np.mean(ts), sum(t == 1 for t in ts)))

# --- init irrelevance at sigma_end=0.2, seed 42
Wd, _ = som_lab.train_som(Xz, steps=10000, alpha=(0.01, 0.01), sigma=(3.0, 0.2), seed=42, init="data")
Wn, _ = som_lab.train_som(Xz, steps=10000, alpha=(0.01, 0.01), sigma=(3.0, 0.2), seed=42, init="normal")
Wp, _ = som_lab.train_som(Xz, steps=10000, alpha=(0.01, 0.01), sigma=(3.0, 0.2), seed=42, init="pca")
print("\ninit check at s_end=0.2 seed42: data==normal:", np.array_equal(Wd, Wn),
      " max|data-normal| %.2e  max|data-pca| %.2e" % (np.abs(Wd - Wn).max(), np.abs(Wd - Wp).max()))