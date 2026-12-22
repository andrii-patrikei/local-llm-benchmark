import numpy as np, som_lab as som

X, Xz, y = som.load_iris()
rows, cols = 8, 5
pl = X[:, 2]  # raw petal length

def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 2 or a.std() == 0 or b.std() == 0: return np.nan
    return float(np.corrcoef(a, b)[0, 1])

rs_col, rs_row, rs_w = [], [], []
setosa_lt_virg = 0   # seeds where setosa-majority mean col < virginica-majority mean col
virg_lt_setosa = 0
overlap = 0          # seeds where column ranges [min,max] of the two groups intersect
setosa_mean_lt = []  # per-seed difference of mean columns
for s in range(20):
    W, _ = som.train_som(Xz, seed=s)
    bmu = som.node_species(Xz, W, y)
    used = np.unique(bmu)
    node_pl, node_col, node_row, maj = [], [], [], []
    for k in used:
        idx = bmu == k
        node_pl.append(pl[idx].mean())
        node_col.append(k % cols)
        node_row.append(k // cols)
        sp, cnt = np.unique(y[idx], return_counts=True)
        maj.append(sp[cnt.argmax()])
    node_pl = np.array(node_pl); node_col = np.array(node_col)
    rs_col.append(pearson(node_col, node_pl))
    rs_row.append(pearson(node_row, node_pl))
    rs_w.append(pearson(np.repeat(node_col, (bmu[:,None]==used[None,:]).sum(0)), np.repeat(node_pl,(bmu[:,None]==used[None,:]).sum(0))))
    maj = np.array(maj)
    sc = node_col[maj == 'setosa']; vc = node_col[maj == 'virginica']
    sm, vm = sc.mean(), vc.mean()
    setosa_mean_lt.append(sm - vm)
    if sm < vm: setosa_lt_virg += 1
    if vm < sm: virg_lt_setosa += 1
    if len(sc) and len(vc) and not (sc.max() < vc.min() or vc.max() < sc.min()):
        overlap += 1

rs_col = np.array(rs_col)
print("mean |r| col:", round(float(np.nanmean(np.abs(rs_col))), 4))
print("mean r col:", round(float(np.nanmean(rs_col)), 4))
print("per-seed r col:", np.round(rs_col, 3))
print("mean |r| row:", round(float(np.nanmean(np.abs(rs_row))), 4))
print("mean |r| weighted col:", round(float(np.nanmean(np.abs(rs_w))), 4))
print("seeds setosa-mean-col < virginica-mean-col:", setosa_lt_virg, "/20; opposite:", virg_lt_setosa)
print("mean diff (setosa-virg mean col):", round(float(np.mean(setosa_mean_lt)), 3),
      "range", round(min(setosa_mean_lt),2), round(max(setosa_mean_lt),2))
print("seeds with overlapping column ranges:", overlap, "/20")
