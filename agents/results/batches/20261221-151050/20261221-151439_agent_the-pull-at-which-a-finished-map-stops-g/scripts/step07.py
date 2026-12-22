import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
Xsub = Xz[y!='setosa']; isset=(y=='setosa')

def node_share(W1,W2,rows,cols):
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
    return len(A1&A2)/len(A1), len(B1&B2)/len(B1), float(np.mean(np.isin(a2[isset],list(A1))))

seeds=list(range(100,120))
res={}
for rows,cols in [(8,5),(16,10)]:
    for amode,al in [('a_over_exp',None),('const',(0.008,0.008)),('decay',None)]:
        a0=0.008/np.exp(-0.5)
        A=(a0,a0) if amode=='a_over_exp' else ((a0,0.008) if amode=='decay' else al)
        vA=[];vB=[];vS=[]
        for seed in seeds:
            W1,_=som_lab.train_som(Xz,rows=rows,cols=cols,seed=seed)
            W2,_=som_lab.train_som(Xsub,rows=rows,cols=cols,steps=2000,alpha=A,
                                   sigma=(1.0,1.0),seed=seed+1000,init=W1)  # phase-2 order from a different seed
            nA,nB,nS=node_share(W1,W2,rows,cols); vA.append(nA);vB.append(nB);vS.append(nS)
        res[(rows,cols,amode)]=(np.mean(vA),np.std(vA),np.mean(vB),np.std(vB),np.mean(vS),np.std(vS))
        print(f'{rows}x{cols} {amode:11s} nodeA={np.mean(vA):.3f}+-{np.std(vA):.3f}  nodeB={np.mean(vB):.3f}+-{np.std(vB):.3f}  sampA={np.mean(vS):.3f}+-{np.std(vS):.3f}  (20 seeds)')
for amode in ['a_over_exp','const','decay']:
    dA=res[(8,5,amode)][0]-res[(16,10,amode)][0]; dB=res[(8,5,amode)][2]-res[(16,10,amode)][2]; dS=res[(8,5,amode)][4]-res[(16,10,amode)][4]
    print(f'{amode:11s} diff(8x5-16x10): nodeA={dA:+.3f} nodeB={dB:+.3f} sampA={dS:+.3f}')
# side metrics at pull=0.008, a_over_exp, 10 seeds
for rows,cols in [(8,5),(16,10)]:
    qe1=[];qe2=[];te2=[];pu=[]
    for seed in range(100,110):
        W1,_=som_lab.train_som(Xz,rows=rows,cols=cols,seed=seed)
        W2,_=som_lab.train_som(Xsub,rows=rows,cols=cols,steps=2000,
             alpha=(0.008/np.exp(-0.5),)*2,sigma=(1.0,1.0),seed=seed,init=W1)
        e=som_lab.evaluate(Xz,W2,y,rows,cols); qe1.append(som_lab.evaluate(Xz,W1,y,rows,cols)['qe']); te2.append(e['te']); pu.append(e['purity']); qe2.append(e['qe'])
    print(f'{rows}x{cols} side: QE {np.mean(qe1):.4f}->{np.mean(qe2):.4f}  TE {np.mean(te2):.4f}  purity {np.mean(pu):.4f}')