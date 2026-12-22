import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def transforms(rows, cols):
    k = np.arange(rows*cols)
    r, c = k // cols, k % cols
    return {
        'id': k,
        'flip_rows': (rows-1-r)*cols + c,
        'flip_cols': r*cols + (cols-1-c),
        'flip_both': (rows-1-r)*cols + (cols-1-c),
    }

T = transforms(rows, cols)
# sanity: each transform is a permutation
for name, t in T.items():
    assert np.array_equal(np.sort(t), np.arange(rows*cols))

Ws = {}
for s in range(20):
    W, _ = som_lab.train_som(Xz, seed=s)
    Ws[s] = W

def pair_rms(WA, WB):
    best = {}
    for name, t in T.items():
        d = WA - WB[t]           # (40,4)
        best[name] = (np.sqrt(np.mean(d**2)), np.sqrt(np.mean(np.sum(d**2, axis=1))))
    return best

pairs = []
for i in range(20):
    for j in range(i+1, 20):
        b = pair_rms(Ws[i], Ws[j])
        best_name = min(b, key=lambda n: b[n][0])
        pairs.append(dict(i=i, j=j, best=best_name,
                          rms_id=b['id'][0], rms_best=b[best_name][0],
                          rms_node_id=b['id'][1], rms_node_best=b[best_name][1]))

import collections
print("best-transform counts:", collections.Counter(p['best'] for p in pairs))
rid = np.array([p['rms_id'] for p in pairs])
rb  = np.array([p['rms_best'] for p in pairs])
rnid= np.array([p['rms_node_id'] for p in pairs])
rnb = np.array([p['rms_node_best'] for p in pairs])

print(f"pairs={len(pairs)}")
print(f"median RMS aligned (per-entry)  = {np.median(rb):.4f}   target <0.15")
print(f"median RMS unaligned            = {np.median(rid):.4f}   target >0.35")
print(f"frac aligned <0.25              = {np.mean(rb<0.25):.3f}  target >=0.80")
print(f"frac aligned >0.25              = {np.mean(rb>0.25):.3f}  wrong if >0.20")
print(f"reduction of median             = {(np.median(rid)-np.median(rb))/np.median(rid):.3f}  wrong if <0.30")
print(f"[per-node reading] median aligned {np.median(rnb):.4f}, unaligned {np.median(rnid):.4f}, frac<0.5 {np.mean(rnb<0.5):.3f}, frac>0.5 {np.mean(rnb>0.5):.3f}, reduction {(np.median(rnid)-np.median(rnb))/np.median(rnid):.3f}")
print(f"aligned range: [{rb.min():.4f}, {rb.max():.4f}], mean {rb.mean():.4f}")
print(f"unaligned range: [{rid.min():.4f}, {rid.max():.4f}], mean {rid.mean():.4f}")
# per-pair worst cases
worst = sorted(pairs, key=lambda p:-p['rms_best'])[:5]
for p in worst: print("worst:", p['i'], p['j'], p['best'], round(p['rms_best'],4), "id:", round(p['rms_id'],4))