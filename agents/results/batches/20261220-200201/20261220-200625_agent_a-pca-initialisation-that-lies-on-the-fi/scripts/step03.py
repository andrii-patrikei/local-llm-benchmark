import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

# 1) init weights really differ between the two inits
Wd = som_lab.initial_weights(Xz, 8, 5, "data", 0)
Wp = som_lab.initial_weights(Xz, 8, 5, "pca", 0)
print("init W0 identical data vs pca?", np.array_equal(Wd, Wp),
      "| max|diff| =", np.abs(Wd - Wp).max())

# 2) trained weights identical per seed?
allsame = True
for s in range(30):
    Wd, _ = som_lab.train_som(Xz, seed=s, init="data")
    Wp, _ = som_lab.train_som(Xz, seed=s, init="pca")
    same = np.array_equal(Wd, Wp)
    if not same:
        allsame = False
        print(f"seed {s}: weights differ, max|diff|={np.abs(Wd-Wp).max():.4f}, "
              f"TE data={som_lab.evaluate(Xz,Wd,y,8,5)['te']:.4f} pca={som_lab.evaluate(Xz,Wp,y,8,5)['te']:.4f}")
print("bitwise-identical weights for all 30 seeds (data vs pca):", allsame)

# 3) TE std on seeds 20-39 as a second seed range
te_d, te_p = [], []
for s in range(20, 40):
    te_d.append(som_lab.evaluate(*som_lab.train_som(Xz, seed=s, init="data"), y, 8, 5)["te"])
    te_p.append(som_lab.evaluate(*som_lab.train_som(Xz, seed=s, init="pca"), y, 8, 5)["te"])
te_d, te_p = np.array(te_d), np.array(te_p)
print(f"seeds 20-39: TE std data={te_d.std(ddof=1):.4f} pca={te_p.std(ddof=1):.4f} ratio={te_p.std(ddof=1)/te_d.std(ddof=1):.3f}")

# 4) does pca init matter at short training (sanity: option is live)?
for steps in (300, 1000):
    Wd, _ = som_lab.train_som(Xz, steps=steps, seed=42, init="data")
    Wp, _ = som_lab.train_som(Xz, steps=steps, seed=42, init="pca")
    print(f"steps={steps}: identical? {np.array_equal(Wd, Wp)}, TE data={som_lab.evaluate(Xz,Wd,y,8,5)['te']:.4f} pca={som_lab.evaluate(Xz,Wp,y,8,5)['te']:.4f}")