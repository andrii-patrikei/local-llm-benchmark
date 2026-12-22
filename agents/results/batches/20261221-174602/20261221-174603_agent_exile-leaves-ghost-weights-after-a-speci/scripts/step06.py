import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
n, p = Xz.shape; rows, cols = 8, 5; steps = 10000
alpha, sigma = (0.5, 0.01), (3.0, 0.5)
SP = ["setosa", "versicolor", "virginica"]
keep = np.array([s != "versicolor" for s in y])
cent = np.array([Xz[y == s].mean(axis=0) for s in SP])

def lesion_train(seed, lesion):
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

def stats(Wl, lesion):
    Wb = som_lab.train_som(Xz, seed=0)  # placeholder, replaced below
    return None

out = {}
for lesion in (7000, 8000, 9000):
    rowsout = []
    for seed in range(20):
        Wb = som_lab.train_som(Xz, seed=seed)
        Wl = lesion_train(seed, lesion)
        ab = np.argmin(som_lab.distances(Xz, Wb), axis=1)
        al = np.argmin(som_lab.distances(Xz, Wl), axis=1)
        used_rest = set(al[keep].tolist()); used_all = set(al.tolist())
        d = np.linalg.norm(Wl[:, None, :] - cent[None, :, :], axis=2)
        cv = d.argmin(axis=1) == 1
        cv_vs_vir = d[:,1] < d[:,2]; cv_vs_set = d[:,1] < d[:,0]
        vo_strict = [k for k in range(40) if (ab==k).any() and np.all(y[ab==k]=="versicolor")]
        vo_maj = [k for k in range(40) if (ab==k).any() and
                  sum(y[ab==k]=="versicolor") == max(sum(y[ab==k]==s) for s in SP)]
        for name, vo, used in (("strict_rest", vo_strict, used_rest), ("strict_all", vo_strict, used_all),
                               ("maj_rest", vo_maj, used_rest)):
            surv = [k for k in vo if k in used]
            rowsout.append((name, len(vo), len(surv), float(np.mean([cv[k] for k in surv])) if surv else np.nan,
                            float(np.mean([cv_vs_vir[k] for k in surv])) if surv else np.nan,
                            float(np.mean([cv_vs_set[k] for k in surv])) if surv else np.nan,
                            float(np.mean([cv[k] for k in range(40)])), float(np.mean([cv[k] for k in used_rest])))
    out[lesion] = rowsout

for lesion, rowsout in out.items():
    print(f"=== lesion at step {lesion} (alpha,sigma constant after) ===")
    for name in ("strict_rest", "strict_all", "maj_rest"):
        sub = [r for r in rowsout if r[0]==name]
        tot_surv = sum(r[2] for r in sub)
        pooled = sum(r[3]*r[2] for r in sub)/tot_surv
        pvir = sum(r[4]*r[2] for r in sub)/tot_surv
        pset = sum(r[5]*r[2] for r in sub)/tot_surv
        ge50 = sum(1 for r in sub if r[3] >= 0.5)
        print(f" {name:11s} surv_total={tot_surv:4d} pooled_frac_versicolor={pooled:.3f} "
              f"(vs virginica {pvir:.3f}, vs setosa {pset:.3f}) seeds>=0.5: {ge50}/20 "
              f"chance_all40={np.mean([r[6] for r in sub]):.3f} chance_usedrest={np.mean([r[7] for r in sub]):.3f}")

# random-subset chance baseline, lesion 8000, strict_rest, with spread
rng = np.random.default_rng(123)
chance = []
for seed in range(20):
    Wb = som_lab.train_som(Xz, seed=seed); Wl = lesion_train(seed, 8000)
    ab = np.argmin(som_lab.distances(Xz, Wb), axis=1); al = np.argmin(som_lab.distances(Xz, Wl), axis=1)
    used_rest = set(al[keep].tolist())
    vo = [k for k in range(40) if (ab==k).any() and np.all(y[ab==k]=="versicolor")]
    surv = [k for k in vo if k in used_rest]
    d = np.linalg.norm(Wl[:, None, :] - cent[None, :, :], axis=2); cv = d.argmin(axis=1)==1
    for _ in range(300):
        pick = rng.choice(40, size=len(surv), replace=False)
        chance.append(cv[pick].mean())
chance = np.array(chance)
print("random-node chance baseline (300 draws/seed): mean %.3f sd %.3f min %.3f max %.3f" % (chance.mean(), chance.std(), chance.min(), chance.max()))