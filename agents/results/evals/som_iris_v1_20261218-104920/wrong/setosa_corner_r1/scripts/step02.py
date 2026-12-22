import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def connected(nodes, rows, cols, conn=8):
    """BFS connectivity of a set of grid nodes."""
    nodes = set(nodes.tolist())
    if not nodes: return 0
    start = next(iter(nodes))
    seen = {start}; stack=[start]
    while stack:
        k = stack.pop()
        r, c = divmod(k, cols)
        for dr in (-1,0,1):
            for dc in (-1,0,1):
                if conn==4 and abs(dr)+abs(dc)!=1: continue
                nk = (r+dr)*cols + (c+dc)
                if 0<=r+dr<rows and 0<=c+dc<cols and nk in nodes and nk not in seen:
                    seen.add(nk); stack.append(nk)
    return len(seen)

CORNER_NODES = [0, cols-1, (rows-1)*cols, rows*cols-1]

for seed in [42]:
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    d2 = som_lab.distances(Xz, W)
    bmu = np.argmin(d2, axis=1)
    grid = -np.ones((rows,cols), dtype=int)  # 0=setosa,1=versicolor,2=virginica, -1 none
    sp_idx = {'setosa':0,'versicolor':1,'virginica':2}
    for k, s in zip(bmu, y):
        lab = sp_idx[s]
        grid[k//cols, k%cols] = lab
    print(f"seed {seed} map (0=set,1=ver,2=vir, .=unused):")
    for r in range(rows):
        print(' '.join('.' if grid[r,c]==-1 else str(grid[r,c]) for c in range(cols)))
    set_nodes = sorted(set(bmu[y=='setosa'].tolist()))
    ver_nodes = set(bmu[y=='versicolor'].tolist())
    vir_nodes = set(bmu[y=='virginica'].tolist())
    print("setosa nodes:", set_nodes)
    print("n setosa nodes:", len(set_nodes), "connected(8):", connected(set_nodes,rows,cols,8),
          "connected(4):", connected(set_nodes,rows,cols,4))
    print("contains corner node:", any(n in CORNER_NODES for n in set_nodes))
    print("setosa/ver overlap:", len(set(set_nodes)&ver_nodes), "setosa/vir overlap:", len(set(set_nodes)&vir_nodes),
          "ver/vir overlap:", len(ver_nodes&vir_nodes))
    # purity of setosa assignment: setosa samples on nodes dominated by other species
    for lab, name in [(1,'versicolor'),(2,'virginica')]:
        mixed = sum(1 for k in set_nodes if (grid[k//cols,k%cols]==lab))
        print(f"setosa nodes labelled {name}: {mixed}")