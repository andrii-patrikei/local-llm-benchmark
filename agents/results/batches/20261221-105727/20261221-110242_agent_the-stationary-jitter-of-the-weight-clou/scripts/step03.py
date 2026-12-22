import numpy as np, som_lab, json
X, Xz, y = som_lab.load_iris()
settings = [(0.5,0.5),(0.25,0.5),(1.0,1.0),(0.5,1.0),(0.1,0.5),
            (0.4,1.0),(0.05,0.5),(0.02,0.5),(0.2,0.25)]
res = {}
for a, s in settings:
    r = a / s**2
    msd2, msd1, qes, tes = [], [], [], []
    for seed in range(10):
        W0 = np.load(f'tmp/base_{seed}.npy')
        W1, _ = som_lab.train_som(Xz, steps=1000, alpha=(a,a), sigma=(s,s), seed=seed, init=W0)
        W2, _ = som_lab.train_som(Xz, steps=1000, alpha=(a,a), sigma=(s,s), seed=seed, init=W1)
        msd1.append(float(((W1-W0)**2).sum(axis=1).mean()))
        msd2.append(float(((W2-W1)**2).sum(axis=1).mean()))
        m = som_lab.evaluate(Xz, W2, y, 8, 5)
        qes.append(m['qe']); tes.append(m['te'])
    res[f"{a},{s}"] = dict(r=r, msd1=msd1, msd2=msd2, qe=qes, te=tes)
    print(f"a={a:4} s={s:4} r={r:6.3f} | MSD1={np.mean(msd1):8.4f} MSD2={np.mean(msd2):8.4f} "
          f"QE={np.mean(qes):.4f} TE={np.mean(tes):.4f}")
json.dump(res, open('tmp/scan.json','w'))