import numpy as np, som_lab

def spearman(a, b):
    def rank(x):
        x = np.asarray(x, float); order = np.argsort(x, kind='stable')
        r = np.empty(len(x)); i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and x[order[j+1]] == x[order[i]]: j += 1
            r[order[i:j+1]] = (i + j) / 2.0
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0,1])

# hand check: x=1..4, y=[1,4,2,3] -> known rho 0.714286
print("hand check:", round(spearman([1,2,3,4],[1,4,2,3]),6), "expect 0.714286")

X, Xz, y = som_lab.load_iris()
vers = np.where(y == 'versicolor')[0]; virg = np.where(y == 'virginica')[0]
rows, cols = 8, 5
rhos_all, rhos_used, counts60, counts60u = [], [], 0, 0
for seed in range(20):
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    bmu = som_lab.node_species(Xz, W, y)  # node index per sample
    used = np.zeros(rows*cols, bool); used[bmu] = True
    def centroid(idx):
        rc = bmu[idx] // cols; cc = bmu[idx] % cols
        return np.array([rc.mean(), cc.mean()])
    cv, cg = centroid(vers), centroid(virg)
    v = cg - cv
    grid = np.array([[k // cols, k % cols] for k in range(rows*cols)], float)
    proj = grid @ v
    rho_all = spearman(proj, W[:, 2])
    rho_used = spearman(proj[used], W[used, 2])
    rhos_all.append(rho_all); rhos_used.append(rho_used)
    counts60 += abs(rho_all) > 0.60; counts60u += abs(rho_used) > 0.60
    print(f"seed {seed:2d} rho_all={rho_all:+.3f} rho_used={rho_used:+.3f} |v|={np.hypot(*v):.2f}")
ra, ru = np.abs(rhos_all), np.abs(rhos_used)
print("median |rho| all nodes:", round(float(np.median(ra)),4), "used nodes:", round(float(np.median(ru)),4))
print("mean |rho| all:", round(float(ra.mean()),4), "min/max:", round(ra.min(),3), round(ra.max(),3))
print("seeds |rho|>0.60: all nodes", counts60, "used nodes", counts60u, "of 20")
print("all signed rhos:", np.round(rhos_all,3))