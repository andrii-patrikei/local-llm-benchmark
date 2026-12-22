import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
seeds = list(range(1, 21))
alphas = [0.01, 0.02, 0.04, 0.08]
cont_steps = 2000

qe_base = np.zeros(len(seeds))
disp = {a: np.zeros((len(seeds), rows*cols)) for a in alphas}  # ||delta|| per node
qe_cont = {a: np.zeros(len(seeds)) for a in alphas}

for i, s in enumerate(seeds):
    Wb, _ = som_lab.train_som(Xz, seed=s)
    qe_base[i] = som_lab.evaluate(Xz, Wb, y, rows, cols)["qe"]
    for a in alphas:
        Wc, _ = som_lab.train_som(Xz, steps=cont_steps, alpha=(a, a),
                                  sigma=(0.5, 0.5), seed=s, init=Wb)
        disp[a][i] = np.linalg.norm(Wc - Wb, axis=1)
        qe_cont[a][i] = som_lab.evaluate(Xz, Wc, y, rows, cols)["qe"]

# D = RMS over nodes and seeds of ||delta||
D = {a: float(np.sqrt(np.mean(disp[a]**2))) for a in alphas}
print("baseline mean QE:", qe_base.mean(), " per-seed range:", qe_base.min(), qe_base.max())
for a in alphas:
    per_seed_d = np.sqrt(np.mean(disp[a]**2, axis=1))  # RMS over nodes, per seed
    print(f"alpha={a}: D={D[a]:.6f}  mean per-seed d={per_seed_d.mean():.6f} "
          f" spread(min,max)=({per_seed_d.min():.6f},{per_seed_d.max():.6f})  "
          f"meanQE={qe_cont[a].mean():.6f} dQE%={100*(qe_cont[a].mean()-qe_base.mean())/qe_base.mean():+.2f}")

la = np.log(np.array(alphas)); lD = np.log(np.array([D[a] for a in alphas]))
slope = np.polyfit(la, lD, 1)[0]
print("log-log slope:", slope, " intercept:", np.polyfit(la, lD, 1)[1])
print("D(0.04)/D(0.01) =", D[0.04]/D[0.01], " D(0.08)/D(0.01) =", D[0.08]/D[0.01])
# per-seed check of quadrupling
ratio = np.sqrt(np.mean(disp[0.04]**2, axis=1)) / np.sqrt(np.mean(disp[0.01]**2, axis=1))
print("per-seed D ratio (0.04 vs 0.01): min %.2f med %.2f max %.2f" % (ratio.min(), np.median(ratio), ratio.max()))
# QE change per seed
for a in alphas:
    dq = (qe_cont[a] - qe_base)/qe_base
    print(f"alpha={a}: per-seed QE change %: min {100*dq.min():+.2f} med {100*np.median(dq):+.2f} max {100*dq.max():+.2f}")