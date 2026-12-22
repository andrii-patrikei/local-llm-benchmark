import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
print("species order:", np.unique(y, return_counts=True))
setosa = np.array([s == 'setosa' for s in y])
cols = 5; rows = 8
corners = [0, cols-1, (rows-1)*cols, rows*cols-1]

def setosa_metrics(W):
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    # purity of setosa samples: majority species of their node is setosa
    correct = 0
    for node in np.unique(assign[setosa]):
        m = assign == node
        _, counts = np.unique(y[m], return_counts=True)
        maj = y[m][np.argmax(counts)]
        correct += int((y[setosa] == maj).sum()) if maj == 'setosa' else 0
    pur_s = correct / int(setosa.sum())
    # TE over setosa only
    order = np.argsort(d2[setosa], axis=1)
    b1, b2 = order[:,0], order[:,1]
    r1,c1 = np.divmod(b1, cols); r2,c2 = np.divmod(b2, cols)
    adj = (np.abs(r1-r2)<=1)&(np.abs(c1-c2)<=1)
    te_s = float((~adj).mean())
    return pur_s, te_s

rowsout = []
for seed in range(20):
    W, _ = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    # majority species per used node
    maj = {}
    for node in np.unique(assign):
        m = assign == node
        _, counts = np.unique(y[m], return_counts=True)
        maj[node] = y[m][np.argmax(counts)]
    A = any(maj.get(c) == 'setosa' for c in corners)          # corner node is setosa-majority
    B = any(assign[setosa] == c for c in corners)             # some setosa sample's BMU is a corner node
    pur_s, te_s = setosa_metrics(W)
    S = pur_s - te_s
    rowsout.append((seed, pur_s, te_s, S, A, B, sorted([c for c in corners if maj.get(c)=='setosa']),
                    sorted([int(c) for c in np.unique(assign[setosa]) if c in corners])))

print("seed purS  teS   S     cornerMajorityA  cornerBMU_B  cornerNodes(setosa-maj)")
for r in rowsout:
    print(f"{r[0]:2d} {r[1]:.3f} {r[2]:.3f} {r[3]:+.3f}   {r[4]!s:5} {r[5]!s:5} {r[6]} {r[7]}")

for key, idx in [("A",4), ("B",5)]:
    cor = [r for r in rowsout if r[idx]]
    non = [r for r in rowsout if not r[idx]]
    mc = np.mean([r[3] for r in cor]); mn = np.mean([r[3] for r in non])
    print(f"reading {key}: n_corner={len(cor)} n_non={len(non)} meanS_corner={mc:.4f} meanS_non={mn:.4f} diff={mc-mn:+.4f}")

# seed 42 check
W42, _ = som_lab.train_som(Xz, seed=42)
d2 = som_lab.distances(Xz, W42); assign = np.argmin(d2, axis=1)
pur42, te42 = setosa_metrics(W42)
A42 = any(np.argmax(np.bincount([ {'setosa':0,'versicolor':1,'virginica':2}[s] for s in y[assign==c]])) == 0 for c in corners if (assign==c).any())
print(f"seed42: purS={pur42:.3f} teS={te42:.3f} S={pur42-te42:+.3f} cornerBMU_of_setosa={[int(c) for c in np.unique(assign[setosa]) if c in corners]}")