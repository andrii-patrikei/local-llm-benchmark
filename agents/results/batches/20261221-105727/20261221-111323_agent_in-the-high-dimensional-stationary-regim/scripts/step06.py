import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5; K = rows*cols
D=np.sqrt(((Xz[:,None,:]-Xz[None,:,:])**2).sum(-1)); np.fill_diagonal(D,np.inf)
d3=np.sort(D,axis=1)[:,2]
def grid_n(k):
    r,c=divmod(k,cols); o=[]
    if r>0: o.append(k-cols)
    if r<rows-1: o.append(k+cols)
    if c>0: o.append(k-1)
    if c<cols-1: o.append(k+1)
    return o
def fit(x,yv):
    x=np.asarray(x,float); yv=np.asarray(yv,float); dx=x-x.mean(); dy=yv-yv.mean()
    return (dx*dy).sum()/(dx*dx).sum(), (dx*dy).sum()/np.sqrt((dx*dx).sum()*(dy*dy).sum())
acc={}
for s in range(20):
    W,_=som_lab.train_som(Xz, seed=s); nd=som_lab.node_species(Xz,W,y)
    cnt=np.bincount(nd,minlength=K).astype(float); md3=np.bincount(nd,weights=d3,minlength=K)/np.maximum(cnt,1); occ=cnt>0
    WD=np.sqrt(((W[:,None,:]-W[None,:,:])**2).sum(-1)); np.fill_diagonal(WD,np.inf); srt=np.sort(WD,axis=1)
    sp={'grid':np.array([np.mean([np.linalg.norm(W[k]-W[j]) for j in grid_n(k)]) for k in range(K)]),
        'min':srt[:,0],'k3':srt[:,:3].mean(1),'k5':srt[:,:5].mean(1)}
    lg=np.log(md3[occ])
    for k,v in sp.items():
        b,r=fit(lg,np.log(v[occ])); acc.setdefault(k,[]).append((b,r))
    for rad in (0.4,0.8):
        c=(WD<rad).sum(1).astype(float)[occ]
        b,r=fit(lg,np.log(np.maximum(c,0.5))); acc.setdefault('cnt%.1f'%rad,[]).append((-b,-r))
print("20 seeds | median exponent, #in[0.5,0.8], #corr>0.5, med|corr|, WRONG-if(med outside 0.25-1.0 OR <10 seeds corr>0.5)")
for k in ['grid','min','k3','k5','cnt0.4','cnt0.8']:
    a=np.array(acc[k])
    wrong=(np.median(a[:,0])<0.25 or np.median(a[:,0])>1.0) or (a[:,1]>0.5).sum()<10
    print("%-7s med %+.3f  range %+.3f..%+.3f  in-band %2d/20  corr>0.5 %2d/20  med|r| %.3f  WRONG=%s" %
          (k, np.median(a[:,0]), a[:,0].min(), a[:,0].max(), ((a[:,0]>=0.5)&(a[:,0]<=0.8)).sum(), (a[:,1]>0.5).sum(), np.median(np.abs(a[:,1])), wrong))