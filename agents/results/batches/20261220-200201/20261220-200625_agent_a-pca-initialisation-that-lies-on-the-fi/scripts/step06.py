import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def mirror_idx(k):  # flip column within each row of the grid
    r, c = divmod(k, cols)
    return r * cols + (cols - 1 - c)

identical = mirrored = other = 0
qe_exact = pu_exact = te_exact = True
for s in range(30):
    Wd, _ = som_lab.train_som(Xz, seed=s, init="data")
    Wp, _ = som_lab.train_som(Xz, seed=s, init="pca")
    if np.array_equal(Wd, Wp): identical += 1
    elif np.array_equal(Wp[[mirror_idx(k) for k in range(40)]], Wd): mirrored += 1
    else: other += 1
    evd = som_lab.evaluate(Xz, Wd, y, rows, cols)
    evp = som_lab.evaluate(Xz, Wp, y, rows, cols)
    te_exact &= evd["te"] == evp["te"]; qe_exact &= evd["qe"] == evp["qe"]; pu_exact &= evd["purity"] == evp["purity"]
print(f"30 seeds: bitwise-identical={identical}, mirror-identical={mirrored}, other={other}")
print(f"exact-equal per seed over 30 seeds: TE={te_exact} QE={qe_exact} purity={pu_exact}")

# second seed range 20-39 TE std (fixed unpacking)
te_d, te_p = [], []
for s in range(20, 40):
    Wd, _ = som_lab.train_som(Xz, seed=s, init="data"); te_d.append(som_lab.evaluate(Xz, Wd, y, rows, cols)["te"])
    Wp, _ = som_lab.train_som(Xz, seed=s, init="pca");  te_p.append(som_lab.evaluate(Xz, Wp, y, rows, cols)["te"])
te_d, te_p = np.array(te_d), np.array(te_p)
print(f"seeds 20-39: TE std data={te_d.std(ddof=1):.4f} pca={te_p.std(ddof=1):.4f} ratio={te_p.std(ddof=1)/te_d.std(ddof=1):.3f}, TE arrays identical={np.array_equal(te_d,te_p)}")

# sanity: pca init is live at short training
for steps in (300, 1000):
    Wd, _ = som_lab.train_som(Xz, steps=steps, seed=42, init="data")
    Wp, _ = som_lab.train_som(Xz, steps=steps, seed=42, init="pca")
    print(f"steps={steps}: identical weights? {np.array_equal(Wd,Wp)} | TE data={som_lab.evaluate(Xz,Wd,y,rows,cols)['te']:.4f} pca={som_lab.evaluate(Xz,Wp,y,rows,cols)['te']:.4f}")