import numpy as np
from som_lab import load_iris, train_som, evaluate, distances

X, Xz, y = load_iris()
setosa_idx = np.where(y == "setosa")[0]

def readings(W):
    d2 = distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    out = {}
    # majority species per node
    maj = {}
    for node in np.unique(assign):
        m = assign == node
        _, counts = np.unique(y[m], return_counts=True)
        maj[node] = y[m][np.argmax(counts)]
    setosa_nodes = {n for n, sp in maj.items() if sp == "setosa"}
    # r1: setosa samples whose node is setosa-majority
    out["s_setosa_on_setosa_nodes"] = float(np.mean([assign[i] in setosa_nodes for i in setosa_idx]))
    # r2: fraction of grid nodes that are setosa-majority
    out["s_nodes_setosa_majority"] = len(setosa_nodes) / 40.0
    # r3: fraction of nodes assigned exclusively setosa samples
    excl = {n for n in np.unique(assign) if set((y[assign==n])) == {"setosa"}}
    out["s_nodes_excl_setosa"] = len(excl) / 40.0
    # r4: distinct nodes used by >=1 setosa sample / 40
    out["s_nodes_used_by_setosa"] = len(set(assign[setosa_idx])) / 40.0
    # r5: all samples on setosa-majority nodes
    out["s_all_on_setosa_nodes"] = float(np.mean([assign[i] in setosa_nodes for i in range(150)]))
    return out

conds = {
    "A.008x2000": dict(alpha=(0.008,0.008), sigma=(1.0,1.0), steps=2000),
    "B.004x4000": dict(alpha=(0.004,0.004), sigma=(1.0,1.0), steps=4000),
    "C.004x2000": dict(alpha=(0.004,0.004), sigma=(1.0,1.0), steps=2000),
}
seeds = range(100, 120)  # 20 seeds
acc = {k: {} for k in conds}
for seed in seeds:
    for name, kw in conds.items():
        W, _ = train_som(Xz, seed=seed, **kw)
        for k, v in readings(W).items():
            acc[name].setdefault(k, []).append(v)

keys = list(readings(train_som(Xz, seed=100, **conds["A.008x2000"])[0]).keys())
for name in conds:
    print(name, {k: round(float(np.mean(acc[name][k])), 4) for k in keys})

def cmp(k):
    A = np.array(acc["A.008x2000"][k]); B = np.array(acc["B.004x4000"][k]); C = np.array(acc["C.004x2000"][k])
    print(f"{k}: |A-B| mean {np.abs(A-B).mean():.4f} max {np.abs(A-B).max():.4f} | C-A mean {(C-A).mean():+.4f} min {(C-A).min():+.4f} max {(C-A).max():+.4f} | n(C-A>=0.15)={int((C-A>=0.15).sum())}/20")
for k in keys:
    cmp(k)