import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(10))
rows = []
for s in seeds:
    Wd, _ = som_lab.train_som(Xz, seed=s, init="data")
    Wn, _ = som_lab.train_som(Xz, seed=s, init="normal")
    rd = som_lab.evaluate(Xz, Wd, y, 8, 5)
    rn = som_lab.evaluate(Xz, Wn, y, 8, 5)
    rows.append((s, rd["nodes_used"], rn["nodes_used"], rd["qe"], rn["qe"], rd["te"], rn["te"], rd["purity"], rn["purity"], np.array_equal(Wd, Wn), np.abs(Wd-Wn).max()))
    print(f"seed {s}: nodes data={rd['nodes_used']} normal={rn['nodes_used']} | QE {rd['qe']:.4f}/{rn['qe']:.4f} | TE {rd['te']:.4f}/{rn['te']:.4f} | identical={rows[-1][9]} maxdiff={rows[-1][10]:.2e}")
nd = np.array([r[1] for r in rows]); nn = np.array([r[2] for r in rows])
print("mean nodes_used: data", nd.mean(), "normal", nn.mean(), "diff", (nn-nd).mean(), "spread of diffs", np.std(nn-nd, ddof=1) if len(nd)>1 else 0)
print("per-seed equal:", int((nn==nd).sum()), "of", len(nd))
qe_d = np.array([r[3] for r in rows]); qe_n=np.array([r[4] for r in rows])
print("mean QE: data %.6f normal %.6f, max abs diff %.2e" % (qe_d.mean(), qe_n.mean(), np.abs(qe_d-qe_n).max()))