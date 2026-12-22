import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
Xsub = Xz[y!='setosa']; isset=(y=='setosa')

def measures(W1,W2,rows,cols):
    a1=np.argmin(som_lab.distances(Xz,W1),axis=1); a2=np.argmin(som_lab.distances(Xz,W2),axis=1)
    A1=set(np.unique(a1[isset]).tolist()); A2=set(np.unique(a2[isset]).tolist())
    def maj(a):
        B=set()
        for k in range(rows*cols):
            m=a==k
            if m.sum():
                cs={s:(y[m]==s).sum() for s in ['setosa','versicolor','virginica']}
                if cs['setosa']>0 and cs['setosa']==max(cs.values()): B.add(k)
        return B
    B1=maj(a1); B2=maj(a2)
    return len(A1&A2)/len(A1), (len(B1&B2)/len(B1) if B1 else np.nan), float(np.mean(np.isin(a2[isset],list(A1)))), len(A1), len(B1)

pulls=[0.002,0.004,0.008,0.016,0.032,0.064,0.128,0.25]
for rows,cols in [(8,5),(16,10)]:
    print(f'--- {rows}x{cols} (10 seeds, alpha=pull/exp(-0.5) const, sigma=1.0) ---')
    print(' pull   nodeA   nodeB   sampA   |A1|   |B1|')
    for p in pulls:
        acc=[[],[],[],[],[]]
        for seed in range(100,110):
            W1,_=som_lab.train_som(Xz,rows=rows,cols=cols,seed=seed)
            W2,_=som_lab.train_som(Xsub,rows=rows,cols=cols,steps=2000,
                 alpha=(p/np.exp(-0.5),)*2, sigma=(1.0,1.0), seed=seed, init=W1)
            m=measures(W1,W2,rows,cols)
            for i,v in enumerate(m): acc[i].append(v)
        print(f'{p:<6} ' + '  '.join(f'{np.mean(a):.3f}' for a in acc))