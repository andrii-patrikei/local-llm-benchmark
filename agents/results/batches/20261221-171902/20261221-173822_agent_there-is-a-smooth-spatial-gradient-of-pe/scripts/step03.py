import numpy as np, som_lab as som

X, Xz, y = som.load_iris()
rows, cols = 8, 5
pl = X[:, 2]

def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

row_dir = 0; row_overlap = 0; mid_between = 0
rs_col, rs_row = [], []
for s in range(20):
    W, _ = som.train_som(Xz, seed=s)
    bmu = som.node_species(Xz, W, y)
    used = np.unique(bmu)
    npl, ncol, nrow, maj = [], [], [], []
    for k in used:
        idx = bmu == k
        npl.append(pl[idx].mean()); ncol.append(k % cols); nrow.append(k // cols)
        sp, cnt = np.unique(y[idx], return_counts=True)
        maj.append(sp[cnt.argmax()])
    npl = np.array(npl); maj = np.array(maj)
    rs_col.append(spearman(ncol, npl)); rs_row.append(spearman(nrow, npl))
    sr = np.array(nrow)[maj=='setosa']; vr = np.array(nrow)[maj=='virginica']
    if sr.mean() < vr.mean(): row_dir += 1
    if not (sr.max() < vr.min() or vr.max() < sr.min()): row_overlap += 1
    # versicolor between? mean row ordering setosa < versicolor < virginica or reverse
    mr = {sp: np.array(nrow)[maj==sp].mean() for sp in ('setosa','versicolor','virginica')}
    order = sorted(mr, key=mr.get)
    if order == ['setosa','versicolor','virginica'] or order == ['virginica','versicolor','setosa']:
        mid_between += 1

print("spearman |r| col mean:", round(float(np.nanmean(np.abs(rs_col))),4),
      "| row mean:", round(float(np.nanmean(np.abs(rs_row))),4))
print("seeds setosa-mean-row < virginica-mean-row:", row_dir, "/20")
print("seeds overlapping ROW ranges:", row_overlap, "/20")
print("seeds versicolor between setosa & virginica in mean row:", mid_between, "/20")
