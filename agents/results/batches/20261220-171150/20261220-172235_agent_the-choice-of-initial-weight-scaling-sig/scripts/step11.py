import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
for init in ("data", "normal"):
    te, pu = [], []
    for s in range(1, 11):
        W, _ = som_lab.train_som(Xz, seed=s, init=init)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        te.append(round(ev['te'], 4)); pu.append(round(ev['purity'], 4))
    print(init, "TE per seed:", te)
    print(init, "purity per seed:", pu)