import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
mask = y != 'setosa'; Xsub = Xz[mask]
isset = (y == 'setosa')

def defs(W, rows, cols):
    d2 = som_lab.distances(Xz, W); a = np.argmin(d2, axis=1)
    # A: nodes that are BMU of >=1 setosa sample
    A = set(np.unique(a[isset]).tolist())
    # B: nodes whose majority species (over assigned samples) is setosa
    B = set()
    for k in range(rows*cols):
        m = a == k
        if m.sum():
            cnt = {s:(y[m]==s).sum() for s in np.unique(y)}
            mx = max(cnt.values())
            if cnt['setosa'] == mx and cnt['setosa'] > 0: B.add(k)
    return A, B, a

def shares(W1, W2, rows, cols):
    A1,B1,a1 = defs(W1, rows, cols); A2,B2,a2 = defs(W2, rows, cols)
    out = {}
    out['nodeA'] = len(A1 & A2)/len(A1)
    out['nodeB'] = len(B1 & B2)/len(B2) if B1 else np.nan
    out['sampA'] = np.mean(np.isin(a2[isset], list(A1)))       # setosa samples still on old setosa nodes
    out['sampB'] = np.mean(np.isin(a2[isset], list(B1)))
    out['nB1'] = len(B1); out['nA1'] = len(A1)
    return out

def run(rows, cols, seed, pull, amode, seedoff=0):
    W1,_ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    a0 = pull/np.exp(-0.5)
    al = {'const':(pull,pull), 'a_over_exp':(a0,a0), 'decay':(a0,pull)}[amode]
    W2,_ = som_lab.train_som(Xsub, rows=rows, cols=cols, steps=2000, alpha=al,
                             sigma=(1.0,1.0), seed=seed+seedoff, init=W1)
    return W1, W2

for amode in ['const','a_over_exp','decay']:
    res = {}
    for rows,cols in [(8,5),(16,10)]:
        acc = {k:[] for k in ['nodeA','nodeB','sampA','sampB']}
        for seed in range(100,110):
            W1,W2 = run(rows,cols,seed,0.008,amode)
            s = shares(W1,W2,rows,cols)
            for k in acc: acc[k].append(s[k])
        res[(rows,cols)] = {k:np.mean(v) for k,v in acc.items()}
        print(amode, f'{rows}x{cols}', {k:round(v,4) for k,v in res[(rows,cols)].items()})
    d = {k: abs(res[(8,5)][k]-res[(16,10)][k]) for k in ['nodeA','nodeB','sampA','sampB']}
    print('  |diff 8x5 vs 16x10|:', {k:round(v,4) for k,v in d.items()})