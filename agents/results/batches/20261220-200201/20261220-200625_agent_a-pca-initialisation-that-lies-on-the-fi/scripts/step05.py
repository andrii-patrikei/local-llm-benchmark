import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

# 1) init weights really differ between the two inits (seed 0)
_, id_ = som_lab.train_som(Xz, seed=0, init="data", record_every=1)
_, ip_ = som_lab.train_som(Xz, seed=0, init="pca",  record_every=1)
Wd0, Wp0 = id_["W0"], ip_["W0"]
print("init W0 identical data vs pca?", np.array_equal(Wd0, Wp0), "| max|diff| =", np.abs(Wd0-Wp0).max())

# 2) trained weights bitwise identical per seed? (30 seeds)
allsame = True
for s in range(30):
    Wd, _ = som_lab.train_som(Xz, seed=s, init="data")
    Wp, _ = som_lab.train_som(Xz, seed=s, init="pca")
    if not np.array_equal(Wd, Wp):
        allsame = False
        print(f"seed {s}: differ, max|diff|={np.abs(Wd-Wp).max():.4f}, "
              f"TE data={som_lab.evaluate(Xz,Wd,y,8,5)['te']:.4f} pca={som_lab.evaluate(Xz,Wp,y,8,5)['te']:.4f}")
print("bitwise-identical weights, data vs pca, all 30 seeds:", allsame)

# 3) second seed range 20-39 TE std
te_d = np.array([som_lab.evaluate(*som_lab.train_som(Xz, seed=s, init="data"), y, 8, 5)["te"] for s in range(20,40)])
te_p = np.array([som_lab.evaluate(*som_lab.train_som(Xz, seed=s, init="pca"),  y, 8, 5)["te"] for s in range(20,40)])
print(f"seeds 20-39: TE std data={te_d.std(ddof=1):.4f} pca={te_p.std(ddof=1):.4f} ratio={te_p.std(ddof=1)/te_d.std(ddof=1):.3f}, identical={np.array_equal(te_d,te_p)}")

# 4) sanity: pca init does matter at short training (option is live)
for steps in (300, 1000):
    Wd, _ = som_lab.train_som(Xz, steps=steps, seed=42, init="data")
    Wp, _ = som_lab.train_som(Xz, steps=steps, seed=42, init="pca")
    print(f"steps={steps}: weights identical? {np.array_equal(Wd,Wp)} | TE data={som_lab.evaluate(Xz,Wd,y,8,5)['te']:.4f} pca={som_lab.evaluate(Xz,Wp,y,8,5)['te']:.4f}")