import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
n, p = Xz.shape; rows, cols = 8, 5; steps = 10000; lesion = 8000
alpha, sigma = (0.5, 0.01), (3.0, 0.5)
SP = ["setosa", "versicolor", "virginica"]
keep = np.array([s != "versicolor" for s in y])
cent = np.array([Xz[y == s].mean(axis=0) for s in SP])

def lesion_train(seed):
    rng = np.random.default_rng(seed)
    ir = rng.integers(0, n, size=rows*cols); si = rng.integers(0, n, size=steps)
    W = Xz[ir].astype(float)
    r = np.repeat(np.arange(rows), cols).astype(float); c = np.tile(np.arange(cols), rows).astype(float)
    a_c, s_c = som_lab.schedule(lesion, steps, alpha, sigma)
    for t in range(steps):
        if t < lesion:
            a, s = som_lab.schedule(t, steps, alpha, sigma); i = si[t]
        else:
            a, s = a_c, s_c; i = rng.integers(0, n)
            while not keep[i]: i = rng.integers(0, n)
        x = Xz[i]; d2 = ((W-x)**2).sum(axis=1); bmu = int(np.argmin(d2))
        dr = r - bmu//cols; dc = c - bmu % cols
        h = np.exp(-(dr**2+dc**2)/(2.0*s**2)); W += a*h[:,None]*(x-W)
    return W

rng = np.random.default_rng(7)
fr_obs, fr_rand, pvals, base_vo, base_rest_used = [], [], [], [], []
for seed in range(20):
    Wb = som_lab.train_som(Xz, seed=seed)[0]
    Wl = lesion_train(seed)
    ab = np.argmin(som_lab.distances(Xz, Wb), axis=1)
    al = np.argmin(som_lab.distances(Xz, Wl), axis=1)
    d = np.linalg.norm(Wl[:, None, :] - cent[None, :, :], axis=2); cv = d.argmin(axis=1) == 1
    db = np.linalg.norm(Wb[:, None, :] - cent[None, :, :], axis=2); cvb = db.argmin(axis=1) == 1
    vo = [k for k in range(40) if (ab == k).any() and np.all(y[ab == k] == "versicolor")]
    used_rest = set(al[keep].tolist())
    surv = [k for k in vo if k in used_rest]
    obs = float(np.mean([cv[k] for k in surv])) if surv else np.nan
    draws = np.array([cv[rng.choice(40, size=len(surv), replace=False)].mean() for _ in range(2000)])
    pv = float((draws >= obs).mean()) if surv else np.nan
    fr_obs.append(obs); fr_rand.append(draws.mean()); pvals.append(pv)
    base_vo.append(float(np.mean([cvb[k] for k in vo])))
    base_rest_used.append(float(np.mean([cvb[k] for k in used_rest])))
    print(f"seed {seed:2d} surv={len(surv)} obs={obs:.2f} rand_mean={draws.mean():.2f} p(>=obs)={pv:.3f} "
          f"| baseline: vo_nodes {base_vo[-1]:.2f}, used-rest nodes {base_rest_used[-1]:.2f}")

fo = np.array([v for v in fr_obs if not np.isnan(v)])
print("\nprimary reading (lesion at 8000, survivors = BMU of the 100 remaining samples):")
print(" seeds with obs>=0.50:", int((fo >= 0.5).sum()), "/20   mean obs %.3f   median %.3f" % (fo.mean(), np.median(fo)))
print(" mean random-node chance %.3f   seeds where obs > chance: %d/20   mean p(>=obs) %.3f"
      % (np.nanmean(fr_rand), int(np.nansum(np.array(fr_obs) > np.array(fr_rand))), np.nanmean(pvals)))
print(" baseline map: versicolor-only nodes closer to versicolor centroid %.3f; nodes used by remaining samples %.3f"
      % (np.mean(base_vo), np.mean(base_rest_used)))
# side metrics of the lesion maps (QE/TE) vs baseline
qe_l, te_l, qe_b, te_b = [], [], [], []
for seed in range(20):
    Wb = som_lab.train_som(Xz, seed=seed)[0]; Wl = lesion_train(seed)
    qe_l.append(som_lab.quantisation_error(som_lab.distances(Xz, Wl)))
    te_l.append(som_lab.topographic_error(som_lab.distances(Xz, Wl), cols))
    qe_b.append(som_lab.quantisation_error(som_lab.distances(Xz, Wb)))
    te_b.append(som_lab.topographic_error(som_lab.distances(Xz, Wb), cols))
print(" lesion maps QE %.3f TE %.3f | baseline QE %.3f TE %.3f (20 seeds)"
      % (np.mean(qe_l), np.mean(te_l), np.mean(qe_b), np.mean(te_b)))