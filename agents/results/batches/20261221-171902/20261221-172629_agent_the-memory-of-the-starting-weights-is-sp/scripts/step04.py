import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def grids(used, periA, periB):
    g = []
    for k in range(rows*cols):
        ch = '.' if not used[k] else ('P' if (periA[k] or periB[k]) else ('p' if periA[k] else 'u'))
        g.append(ch)
    return g

def show(used, label):
    print(label, "used:", int(used.sum()))
    for r in range(rows):
        print(''.join(used[r*cols:(r+1)*cols]))

# periphery readings:
# A: has >=1 4-neighbor that is an unused NODE (grid interior logic, ignore boarder)
# B: has >=1 neighbor that is unused node OR off-grid (boarder counts as outside)
for seed in [0, 42, 7]:
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, steps=10000, seed=seed)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    used = np.zeros(rows*cols, dtype=bool); used[np.unique(assign)] = True
    A = np.zeros(rows*cols, bool); B = np.zeros(rows*cols, bool)
    for k in range(rows*cols):
        if not used[k]: continue
        r, c = divmod(k, cols)
        nb = []
        if r > 0: nb.append(k-cols)
        if r < rows-1: nb.append(k+cols)
        if c > 0: nb.append(k-1)
        if c < cols-1: nb.append(k+1)
        has_unused_nb = any(not used[n] for n in nb)
        off_grid = (r==0 or r==rows-1 or c==0 or c==cols-1)
        A[k] = has_unused_nb
        B[k] = has_unused_nb or off_grid
    show(used, f"seed {seed}")
    print("  reading A periphery:", int(A.sum()), "base rate:", round(A.sum()/used.sum(),3))
    print("  reading B periphery:", int(B.sum()), "base rate:", round(B.sum()/used.sum(),3))
