import numpy as np
from som_lab import load_iris, train_som, evaluate, distances

X, Xz, y = load_iris()
setosa = (y == "setosa")
n_set = setosa.sum()

def shares(W):
    d2 = distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    # majority species per used node
    maj_setosa_nodes = set()
    for node in np.unique(assign):
        m = assign == node
        _, counts = np.unique(y[m], return_counts=True)
        if y[m][np.argmax(counts)] == "setosa":
            maj_setosa_nodes.add(node)
    s1 = float(np.mean([assign[i] in maj_setosa_nodes for i in np.where(setosa)[0]]))  # setosa samples on setosa-majority nodes
    s2 = len(maj_setosa_nodes) / 40.0  # share of grid nodes that are setosa-majority
    return s1, s2

conds = {
    "A_pull.008_2000": dict(alpha=(0.008,0.008), sigma=(1.0,1.0), steps=2000),
    "B_pull.004_4000": dict(alpha=(0.004,0.004), sigma=(1.0,1.0), steps=4000),
    "C_pull.004_2000": dict(alpha=(0.004,0.004), sigma=(1.0,1.0), steps=2000),
}
seeds = range(100, 110)
res = {k: {"s1":[], "s2":[], "qe":[], "te":[], "pur":[]} for k in conds}
for seed in seeds:
    for name, kw in conds.items():
        W, info = train_som(Xz, seed=seed, **kw)
        s1, s2 = shares(W)
        m = evaluate(Xz, W, y, 8, 5)
        res[name]["s1"].append(s1); res[name]["s2"].append(s2)
        res[name]["qe"].append(m["qe"]); res[name]["te"].append(m["te"]); res[name]["pur"].append(m["purity"])

for name in conds:
    r = res[name]
    print(name,
          "s1 mean %.4f (min %.3f max %.3f)" % (np.mean(r["s1"]), min(r["s1"]), max(r["s1"])),
          "| s2 mean %.4f" % np.mean(r["s2"]),
          "| QE %.4f TE %.4f pur %.4f" % (np.mean(r["qe"]), np.mean(r["te"]), np.mean(r["pur"])))

A1,B1,C1 = np.array(res["A_pull.008_2000"]["s1"]), np.array(res["B_pull.004_4000"]["s1"]), np.array(res["C_pull.004_2000"]["s1"])
A2,B2,C2 = np.array(res["A_pull.008_2000"]["s2"]), np.array(res["B_pull.004_4000"]["s2"]), np.array(res["C_pull.004_2000"]["s2"])
print("s1: |A-B| mean %.4f max %.4f | C-A mean %+.4f min %+.4f" % (np.abs(A1-B1).mean(), np.abs(A1-B1).max(), (C1-A1).mean(), (C1-A1).min()))
print("s2: |A-B| mean %.4f max %.4f | C-A mean %+.4f min %+.4f" % (np.abs(A2-B2).mean(), np.abs(A2-B2).max(), (C2-A2).mean(), (C2-A2).min()))
print("per-seed s1 A,B,C:", np.round(A1,3), np.round(B1,3), np.round(C1,3))
print("per-seed s2 A,B,C:", np.round(A2,3), np.round(B2,3), np.round(C2,3))