import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
ns = np.array([s != "setosa" for s in y])
print("non-setosa samples:", ns.sum())

def vv_purity(d2, y, restrict=True):
    assign = np.argmin(d2, axis=1)
    # majority species per used node computed over ALL samples mapped to it
    maj = np.empty(40, dtype=object)
    for node in np.unique(assign):
        _, counts = np.unique(y[assign == node], return_counts=True)
        maj[node] = y[assign == node][np.argmax(counts)]
    if restrict:
        idx = np.where(ns)[0]
        return float((maj[assign[idx]] == y[idx]).mean())
    return float((maj[assign] == y).mean())

seeds = list(range(20))
rows = {}
for sig in [(3.0, 0.5), (5.0, 0.5)]:
    rec = []
    for s in seeds:
        W, info = som_lab.train_som(Xz, sigma=sig, seed=s)
        d2 = som_lab.distances(Xz, W)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        rec.append(dict(seed=s, qe=ev['qe'], te=ev['te'], nu=ev['nodes_used'],
                        vv=vv_purity(d2, y, True), vv_alt=vv_purity(d2, y, False),
                        pur=ev['purity']))
    rows[sig] = rec

for sig in rows:
    r = rows[sig]
    print(f"sigma={sig}: meanTE={np.mean([x['te'] for x in r]):.4f} meanQE={np.mean([x['qe'] for x in r]):.4f} "
          f"meanVV={np.mean([x['vv'] for x in r]):.4f} meanVValt={np.mean([x['vv_alt'] for x in r]):.4f} "
          f"meanPur={np.mean([x['pur'] for x in r]):.4f} meanNodes={np.mean([x['nu'] for x in r]):.2f}")

d_te = np.array([b['te']-a['te'] for a,b in zip(rows[(3.,0.5)], rows[(5.,0.5)])])
d_vv = np.array([b['vv']-a['vv'] for a,b in zip(rows[(3.,0.5)], rows[(5.,0.5)])])
d_va = np.array([b['vv_alt']-a['vv_alt'] for a,b in zip(rows[(3.,0.5)], rows[(5.,0.5)])])
d_qe = np.array([b['qe']-a['qe'] for a,b in zip(rows[(3.,0.5)], rows[(5.,0.5)])])
print("dTE mean %.4f  sd %.4f  min %.4f max %.4f" % (d_te.mean(), d_te.std(ddof=1), d_te.min(), d_te.max()))
print("dVV mean %.4f  sd %.4f  min %.4f max %.4f  n<=-0.02: %d" % (d_vv.mean(), d_vv.std(ddof=1), d_vv.min(), d_vv.max(), (d_vv<=-0.02).sum()))
print("dVValt mean %.4f sd %.4f min %.4f max %.4f n<=-0.02: %d" % (d_va.mean(), d_va.std(ddof=1), d_va.min(), d_va.max(), (d_va<=-0.02).sum()))
print("dQE mean %.4f sd %.4f" % (d_qe.mean(), d_qe.std(ddof=1)))
print("per-seed dVV:", np.round(d_vv,4))
print("per-seed dTE:", np.round(d_te,4))