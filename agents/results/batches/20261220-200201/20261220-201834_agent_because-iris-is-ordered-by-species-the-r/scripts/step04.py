import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
setosa = np.array([s == 'setosa' for s in y])
cols = 5; rows = 8
corners = [0, cols-1, (rows-1)*cols, rows*cols-1]

def setosa_metrics(W):
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    correct = 0
    for node in np.unique(assign[setosa]):
        m = assign == node
        _, counts = np.unique(y[m], return_counts=True)
        maj = y[m][np.argmax(counts)]
        if maj == 'setosa':
            correct += int((y[setosa] == 'setosa').sum())
    pur_s = correct / int(setosa.sum())
    order = np.argsort(d2[setosa], axis=1)
    b1, b2 = order[:,0], order[:,1]
    r1,c1 = np.divmod(b1, cols); r2,c2 = np.divmod(b2, cols)
    adj = (np.abs(r1-r2)<=1)&(np.abs(c1-c2)<=1)
    te_s = float((~adj).mean())
    return pur_s, te_s, assign

rowsout = []
for seed in range(20):
    W, _ = som_lab.train_som(Xz, seed=seed)
    pur_s, te_s, assign = setosa_metrics(W)
    maj = {}
    for node in np.unique(assign):
        m = assign == node
        _, counts = np.unique(y[m], return_counts=True)
        maj[node] = y[m][np.argmax(counts)]
    A = any(maj.get(c) == 'setosa' for c in corners)
    used = set(int(a) for a in assign[setosa])
    B = any(c in used for c in corners)
    rowsout.append((seed, pur_s, te_s, pur_s - te_s, A, B,
                    [c for c in corners if maj.get(c)=='setosa'], sorted(used & set(corners))))

print("seed  purS   teS    S      A    B    cornerSetosaMaj  setosaBMUcorners")
for r in rowsout:
    print(f"{r[0]:2d} {r[1]:.3f} {r[2]:.3f} {r[3]:+.3f}  {str(r[4]):5} {str(r[5]):5} {r[6]} {r[7]}")

for key, idx in [("A",4), ("B",5)]:
    cor = [r for r in rowsout if r[idx]]
    non = [r for r in rowsout if not r[idx]]
    mc = np.mean([r[3] for r in cor]) if cor else float('nan')
    mn = np.mean([r[3] for r in non]) if non else float('nan')
    print(f"reading {key}: n_corner={len(cor)} n_non={len(non)} meanS_corner={mc:.4f} meanS_non={mn:.4f} diff={mc-mn:+.4f}")

W42, _ = som_lab.train_som(Xz, seed=42)
pur42, te42, a42 = setosa_metrics(W42)
print(f"seed42: purS={pur42:.3f} teS={te42:.3f} S={pur42-te42:+.3f} setosa BMU at corners={[int(c) for c in np.unique(a42[setosa]) if int(c) in corners]}")