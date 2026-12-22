import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

W, _ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=4)
bmu = np.argmin(som_lab.distances(Xz, W), axis=1)
set_nodes = set(bmu[y=='setosa'].tolist())
other_nodes = set(bmu[y!='setosa'].tolist())
shared = set_nodes & other_nodes
print("shared node(s) at seed 4:", shared)
for k in shared:
    labs, cnts = np.unique(y[bmu==k], return_counts=True)
    print(" node", k, dict(zip(labs, cnts)))

# which corner(s) does the setosa region touch, over all seeds tested
CORNER_NODES = {0, cols-1, (rows-1)*cols, rows*cols-1}
for seed in [42,0,1,4,7]:
    W, _ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    bmu = np.argmin(som_lab.distances(Xz, W), axis=1)
    sn = set(bmu[y=='setosa'].tolist())
    rows_used = sorted({k//cols for k in sn}); cols_used = sorted({k%cols for k in sn})
    touches = [n for n in sorted(sn & CORNER_NODES)]
    print(f"seed {seed}: setosa node rows {rows_used}, cols {cols_used}, corners touched {touches}")