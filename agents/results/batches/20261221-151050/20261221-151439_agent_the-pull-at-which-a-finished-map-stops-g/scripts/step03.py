import som_lab, numpy as np, time
X, Xz, y = som_lab.load_iris()
mask = y != 'setosa'
Xsub = Xz[mask]; ysub = y[mask]
print(Xsub.shape, np.unique(ysub, return_counts=True))

def setosa_nodes(Xz, W, y, rows, cols):
    """nodes that are BMU of at least one setosa sample"""
    b = som_lab.node_species(Xz, W, y)
    return set(b[y == 'setosa'].tolist())

def majority_setosa(Xz, W, y, rows, cols):
    d2 = som_lab.distances(Xz, W)
    a = np.argmin(d2, axis=1)
    out = set()
    for k in range(rows*cols):
        m = a == k
        if m.sum() and np.unique(y[m], return_counts=True)[1].max() == m[y[m]=='setosa'].sum():
            if (y[m]=='setosa').sum() > 0:
                out.add(k)
    return out

def run(rows, cols, seed, pull, amode='const_pull_over_exp', cont_steps=2000):
    W1, i1 = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)          # defaults
    if amode == 'const':
        al = (pull, pull)
    elif amode == 'const_pull_over_exp':
        a0 = pull/np.exp(-0.5); al = (a0, a0)
    elif amode == 'decay':
        a0 = pull/np.exp(-0.5); al = (a0, pull)
    W2, i2 = som_lab.train_som(Xsub, rows=rows, cols=cols, steps=cont_steps,
                               alpha=al, sigma=(1.0, 1.0), seed=seed, init=W1)
    return W1, W2

t0=time.time()
for amode in ['const_pull_over_exp']:
    for rows,cols in [(8,5),(16,10)]:
        shares=[]; shares_maj=[]; n_before=[]; qe1=[]; qe2=[]
        for seed in range(100,110):
            W1,W2 = run(rows,cols,seed,0.008,amode)
            S1 = setosa_nodes(Xz,W1,y,rows,cols); S2 = setosa_nodes(Xz,W2,y,rows,cols)
            shares.append(len(S1 & S2)/len(S1)); n_before.append(len(S1))
            qe1.append(som_lab.quantisation_error(som_lab.distances(Xz,W1)))
            qe2.append(som_lab.quantisation_error(som_lab.distances(Xz,W2)))
        print(amode, rows, cols, 'mean share %.4f'%np.mean(shares), 'sd %.4f'%np.std(shares),
              'per-seed', np.round(shares,3), 'mean nodes before %.1f'%np.mean(n_before),
              'qe1 %.4f qe2 %.4f'% (np.mean(qe1), np.mean(qe2)))
print('elapsed %.1f s'%(time.time()-t0))