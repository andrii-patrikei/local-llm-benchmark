import numpy as np
import som_lab

X, Xz, y = som_lab.load_iris()

def train_som_smallinit(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01),
                        sigma=(3.0,0.5), seed=42, init="normal", scale=0.05):
    """Same as som_lab.train_som but W0 = small random numbers instead of data rows.
    Sample-index draws and everything else kept identical."""
    n = len(Xz)
    rng = np.random.default_rng(seed)
    sample_idx = rng.integers(0, n, size=steps)
    if init == "normal":
        W0 = rng.normal(0.0, scale, size=(rows*cols, Xz.shape[1]))
    elif init == "uniform":
        W0 = rng.uniform(-scale, scale, size=(rows*cols, Xz.shape[1]))
    W = W0.astype(float)
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    for t in range(steps):
        a, s = som_lab.schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols
        dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2) / (2.0 * s**2))
        W += a * h[:, None] * (x - W)
    return W

seeds = list(range(10))
qe_data, qe_norm, qe_unif = [], [], []
te_data, te_norm = [], []
for sd in seeds:
    Wd, _ = som_lab.train_som(Xz, seed=sd)
    Wn = train_som_smallinit(Xz, seed=sd, init="normal", scale=0.05)
    Wu = train_som_smallinit(Xz, seed=sd, init="uniform", scale=0.05)
    rd = som_lab.evaluate(Xz, Wd, y, 8, 5)
    rn = som_lab.evaluate(Xz, Wn, y, 8, 5)
    ru = som_lab.evaluate(Xz, Wu, y, 8, 5)
    qe_data.append(rd["qe"]); qe_norm.append(rn["qe"]); qe_unif.append(ru["qe"])
    te_data.append(rd["te"]); te_norm.append(rn["te"])
    print(f"seed {sd}: QE data={rd['qe']:.4f} norm={rn['qe']:.4f} unif={ru['qe']:.4f} | "
          f"TE data={rd['te']:.4f} norm={rn['te']:.4f} | purity norm={rn['purity']:.4f}")

qd, qn, qu = np.array(qe_data), np.array(qe_norm), np.array(qe_unif)
print("\nMean QE: data-rows=%.4f  normal(0,0.05)=%.4f  uniform(-0.05,0.05)=%.4f"
      % (qd.mean(), qn.mean(), qu.mean()))
print("Mean TE: data=%.4f  normal=%.4f" % (np.array(te_data).mean(), np.array(te_norm).mean()))
wins = int((qn < qd).sum())
wins_u = int((qu < qd).sum())
print(f"normal-init lower QE than data-init in {wins}/10 seeds; uniform in {wins_u}/10")
print("paired diff (norm - data) mean=%.4f std=%.4f" % ((qn-qd).mean(), (qn-qd).std()))