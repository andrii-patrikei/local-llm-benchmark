import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
qe03, qe05, pu03, pu05, te03, te05 = [], [], [], [], [], []
for seed in range(20):
    for a, tag in ((( 0.5, 0.01), 5), ((0.3, 0.01), 3)):
        W, _ = som_lab.train_som(Xz, alpha=(a[0], 0.01), seed=seed)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        if tag == 5:
            qe05.append(ev["qe"]); pu05.append(ev["purity"]); te05.append(ev["te"])
        else:
            qe03.append(ev["qe"]); pu03.append(ev["purity"]); te03.append(ev["te"])
qe03, qe05, pu03, pu05 = map(np.array, (qe03, qe05, pu03, pu05))
print("20 seeds 0-19")
print(f"alpha=0.5: mean QE={qe05.mean():.4f}, mean purity={pu05.mean():.4f}, mean TE={np.mean(te05):.4f}")
print(f"alpha=0.3: mean QE={qe03.mean():.4f}, mean purity={pu03.mean():.4f}, mean TE={np.mean(te03):.4f}")
print(f"QE<0.3706 at alpha=0.3: {(qe03<0.3706).sum()}/20; seeds 0-9: {(qe03[:10]<0.3706).sum()}/10")
d = qe03 - qe05
print(f"paired QE diff mean={d.mean():.5f}, std={d.std():.5f}, seeds with 0.3 lower: {(d<0).sum()}/20")
print(f"purity>=0.96 per seed (alpha=0.3): {(pu03>=0.96).sum()}/20; min={pu03.min():.4f}")
# alternative reading: proportional decay (0.3, 0.006) on seeds 0-9
qe_alt, pu_alt = [], []
for seed in range(10):
    W, _ = som_lab.train_som(Xz, alpha=(0.3, 0.006), seed=seed)
    ev = som_lab.evaluate(Xz, W, y, 8, 5)
    qe_alt.append(ev["qe"]); pu_alt.append(ev["purity"])
print(f"alpha=(0.3,0.006) seeds 0-9: mean QE={np.mean(qe_alt):.4f}, mean purity={np.mean(pu_alt):.4f}")