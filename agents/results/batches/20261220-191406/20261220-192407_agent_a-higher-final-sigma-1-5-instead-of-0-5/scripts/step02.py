import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
mask = (y == "versicolor") | (y == "virginica")

def per_seed(seed, sig_end):
    W, _ = som_lab.train_som(Xz, sigma=(3.0, sig_end), seed=seed)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    r = som_lab.evaluate(Xz, W, y, 8, 5)
    # majority species per node from ALL samples
    maj_all = {}
    for n in np.unique(assign):
        u, c = np.unique(y[assign == n], return_counts=True)
        maj_all[n] = u[np.argmax(c)]
    correct_all = (assign != None) & (y == np.array([maj_all[a] for a in assign]))
    purity_b = float(np.mean(y[mask] == np.array([maj_all[a] for a in assign])[mask]))
    # restricted purity: majority vote using only vs+vg samples
    idx = np.where(mask)[0]
    asg = assign[idx]
    correct_b = 0
    for n in np.unique(asg):
        u, c = np.unique(y[idx][asg == n], return_counts=True)
        correct_b += c.max()
    purity_b_restrict = float(correct_b / len(idx))
    per_sp = {s: float(np.mean(y[(y == s)] == np.array([maj_all[a] for a in assign])[y == s])) for s in ["setosa","versicolor","virginica"]}
    return r, purity_b, purity_b_restrict, per_sp

seeds = range(25)
res = {}
for sig in (0.5, 1.5):
    res[sig] = [per_seed(s, sig) for s in seeds]

for sig in (0.5, 1.5):
    qe = np.mean([r[0]["qe"] for r in res[sig]])
    te = np.mean([r[0]["te"] for r in res[sig]])
    pa = np.mean([r[0]["purity"] for r in res[sig]])
    pb = np.mean([r[1] for r in res[sig]])
    pr = np.mean([r[2] for r in res[sig]])
    vs = np.mean([r[3]["versicolor"] for r in res[sig]])
    vg = np.mean([r[3]["virginica"] for r in res[sig]])
    print(f"sigma_end={sig}: QE {qe:.4f}  TE {te:.4f}  purity_all {pa:.4f}  purity_vv(full-maj) {pb:.4f}  purity_vv(restricted) {pr:.4f}  acc_versicolor {vs:.4f}  acc_virginica {vg:.4f}")

dqe = np.array([a[0]["qe"] for a in res[1.5]]) - np.array([a[0]["qe"] for a in res[0.5]])
dpb = np.array([a[1] for a in res[1.5]]) - np.array([a[1] for a in res[0.5]])
dpr = np.array([a[2] for a in res[1.5]]) - np.array([a[2] for a in res[0.5]])
print(f"dQE mean {dqe.mean():+.4f} sd {dqe.std():.4f}; dpurity_vv(full-maj) mean {dpb.mean():+.4f} sd {dpb.std():.4f}; dpurity_vv(restricted) mean {dpr.mean():+.4f} sd {dpr.std():.4f}")
print(f"seeds with dpb>=0.02: {int((dpb>=0.02).sum())}/25 ; dpr>=0.02: {int((dpr>=0.02).sum())}/25 ; dQE>=0.10: {int((dqe>=0.10).sum())}/25")
dte = np.array([a[0]["te"] for a in res[1.5]]) - np.array([a[0]["te"] for a in res[0.5]])
print(f"dTE mean {dte.mean():+.4f}")