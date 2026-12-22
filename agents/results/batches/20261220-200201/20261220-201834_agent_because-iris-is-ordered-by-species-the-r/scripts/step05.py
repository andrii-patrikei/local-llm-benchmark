import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
setosa = np.array([s == 'setosa' for s in y])
cols = 5; rows = 8
corners = {0, cols-1, (rows-1)*cols, rows*cols-1}

rowsout = []
for seed in range(20):
    W, _ = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    maj = {}
    for node in np.unique(assign):
        m = assign == node
        _, counts = np.unique(y[m], return_counts=True)
        maj[node] = y[m][np.argmax(counts)]
    s_nodes = set(int(a) for a in assign[setosa])
    pur_s = sum(int(((y == 'setosa') & (assign == n)).sum()) for n in s_nodes if maj[n] == 'setosa') / 50
    order = np.argsort(d2[setosa], axis=1)
    b1, b2 = order[:,0], order[:,1]
    r1,c1 = np.divmod(b1, cols); r2,c2 = np.divmod(b2, cols)
    te_s = float((~((np.abs(r1-r2)<=1)&(np.abs(c1-c2)<=1))).mean())
    A = any(n in corners and maj[n]=='setosa' for n in s_nodes)
    B = bool(s_nodes & corners)
    rowsout.append((seed, pur_s, te_s, pur_s-te_s, A, B, sorted(s_nodes)))

print("seed  purS   teS     S      A     B    setosa nodes")
for r in rowsout:
    print(f"{r[0]:2d} {r[1]:.3f} {r[2]:.3f} {r[3]:+.3f}  {str(r[4]):5} {str(r[5]):5} {r[6]}")

for key, idx in [("A",4), ("B",5)]:
    cor = [r for r in rowsout if r[idx]]
    non = [r for r in rowsout if not r[idx]]
    print(f"reading {key}: n_corner={len(cor)} n_non={len(non)}", end="  ")
    if cor and non:
        mc = np.mean([r[3] for r in cor]); mn = np.mean([r[3] for r in non])
        print(f"meanS_corner={mc:.4f} meanS_non={mn:.4f} diff={mc-mn:+.4f}")
    else:
        print("(one group empty)")

# seed 42 with fixed purity
W42, _ = som_lab.train_som(Xz, seed=42)
d2 = som_lab.distances(Xz, W42); assign = np.argmin(d2, axis=1)
s_nodes = set(int(a) for a in assign[setosa])
maj42 = {n: None for n in s_nodes}
for n in s_nodes:
    m = assign == n
    _, counts = np.unique(y[m], return_counts=True)
    maj42[n] = y[m][np.argmax(counts)]
pur42 = sum(int(((y=='setosa')&(assign==n)).sum()) for n in s_nodes if maj42[n]=='setosa')/50
order = np.argsort(d2[setosa], axis=1); b1,b2 = order[:,0],order[:,1]
r1,c1 = np.divmod(b1,cols); r2,c2 = np.divmod(b2,cols)
te42 = float((~((np.abs(r1-r2)<=1)&(np.abs(c1-c2)<=1))).mean())
print(f"seed42: purS={pur42:.3f} teS={te42:.3f} S={pur42-te42:+.3f} setosa nodes={sorted(s_nodes)} corners={sorted(s_nodes & corners)}")