import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
mask = y != 'setosa'; Xsub = Xz[mask]; isset = (y=='setosa')

def stats(W, rows, cols):
    d2 = som_lab.distances(Xz, W); a = np.argmin(d2, axis=1)
    A = set(np.unique(a[isset]).tolist())
    B = set(k for k in range(rows*cols) if (a==k).sum() and
            max((y[a==k]==s).sum() for s in ['setosa','versicolor','virginica'])==(y[a==k]=='setosa').sum() and (y[a==k]=='setosa').sum()>0)
    return a, A, B

# detail for seed 100, 8x5, alpha=pull/exp(-0.5)
for rows,cols in [(8,5),(16,10)]:
    W1,_ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=100)
    W2,_ = som_lab.train_som(Xsub, rows=rows, cols=cols, steps=2000,
                             alpha=(0.008/np.exp(-0.5),)*2, sigma=(1.0,1.0), seed=100, init=W1)
    a1,A1,B1 = stats(W1,rows,cols); a2,A2,B2 = stats(W2,rows,cols)
    moved = np.sum(a2[isset]!=a1[isset])
    # are moved targets adjacent to original node?
    adj=0
    for i in np.where(isset)[0]:
        if a2[i]!=a1[i]:
            r1,c1 = divmod(a1[i],cols); r2,c2 = divmod(a2[i],cols)
            if abs(r1-r2)<=1 and abs(c1-c2)<=1: adj+=1
    print(f'{rows}x{cols}: |A1|={len(A1)} |A2|={len(A2)} A2-A1={len(A2-A1)} |B1|={len(B1)} |B2|={len(B2)} '
          f'moved setosa BMUs={moved}/50 adjacent={adj} nodeA={len(A1&A2)/len(A1):.3f}')
    print('   W1 setosa-region row spread: mean dist moved =',
          round(float(np.sqrt(((W1[a1[isset]]-W2[a2[isset]])**2).sum(1)).mean()),4))