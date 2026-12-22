import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
CORNER_NODES = {0, cols-1, (rows-1)*cols, rows*cols-1}

def connected(nodes, rows, cols, conn=8):
    nodes = set(nodes)
    if not nodes: return 0
    start = next(iter(nodes)); seen={start}; stack=[start]
    while stack:
        k = stack.pop(); r,c = divmod(k,cols)
        for dr in (-1,0,1):
            for dc in (-1,0,1):
                if conn==4 and abs(dr)+abs(dc)!=1: continue
                nr,nc = r+dr,c+dc
                if 0<=nr<rows and 0<=nc<cols:
                    nk=nr*cols+nc
                    if nk in nodes and nk not in seen:
                        seen.add(nk); stack.append(nk)
    return len(seen)

seeds = [42, 0,1,2,3,4,5,6,7,8,9, 100,101,102,103,104]
results=[]
for seed in seeds:
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    d2 = som_lab.distances(Xz, W)
    bmu = np.argmin(d2, axis=1)
    set_nodes = set(bmu[y=='setosa'].tolist())
    ver_nodes = set(bmu[y=='versicolor'].tolist())
    vir_nodes = set(bmu[y=='virginica'].tolist())
    conn8 = connected(set_nodes,rows,cols,8); conn4 = connected(set_nodes,rows,cols,4)
    corner = bool(set_nodes & CORNER_NODES)
    overlap = len(set_nodes & (ver_nodes|vir_nodes))
    # samples of setosa whose node's majority species is not setosa (node purity check)
    grid_lab = np.empty(rows*cols, dtype=int)
    sp={'setosa':0,'versicolor':1,'virginica':2}
    for k in range(rows*cols):
        m = bmu[bmu==k]
        if len(m)==0: grid_lab[k]=-1
        else:
            labs=[sp[s] for s in y[m]]
            grid_lab[k]=np.bincount(labs).argmax()
    stray = sum(1 for i,s in enumerate(y) if s=='setosa' and grid_lab[bmu[i]]!=0)
    results.append((seed,len(set_nodes),conn8,conn4,corner,overlap,stray))
    print(f"seed {seed:3d}: setosa nodes={len(set_nodes):2d} conn8={conn8:2d} conn4={conn4:2d} "
          f"corner={corner!s:5s} overlap_vervir={overlap} stray_setosa={stray}")

R=np.array([[r[1],r[2],r[3],r[4],r[5],r[6]] for r in results], dtype=float)
print(f"\n{len(seeds)} seeds: all setosa 8-connected: {(R[:,1]==R[:,0]).sum()}/{len(seeds)}")
print(f"all setosa 4-connected: {(R[:,2]==R[:,0]).sum()}/{len(seeds)}")
print(f"region contains a corner node: {int(R[:,3].sum())}/{len(seeds)}")
print(f"zero overlap with versicolor+virginica nodes: {(R[:,4]==0).sum()}/{len(seeds)}")
print(f"zero setosa samples on non-setosa-majority nodes: {(R[:,5]==0).sum()}/{len(seeds)}")
print("setosa node count range:", R[:,0].min(), "-", R[:,0].max())