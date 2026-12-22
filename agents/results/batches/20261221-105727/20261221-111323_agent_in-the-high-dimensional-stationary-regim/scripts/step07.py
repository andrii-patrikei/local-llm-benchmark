import numpy as np, som_lab
# (1) corrected hand arithmetic: node density ~ p^(d/(d+4)) = p^(1/2) in 4D; sample-density proxy 1/d3 ~ p^(1/4)
d, n_dim = 4, 4
node_dens_exp = d/(d+4); sample_proxy_exp = 1/n_dim
print("hand arithmetic: node-density exponent p^%.3f, sample-proxy p^%.3f -> ratio %.3f (NOT 0.25)" % (node_dens_exp, sample_proxy_exp, node_dens_exp/sample_proxy_exp))
# (2) grid adjacency size: how many neighbours does grid_n give?
rows, cols = 8, 5; K = rows*cols
def grid_n(k):
    r,c=divmod(k,cols); o=[]
    if r>0: o.append(k-cols)
    if r<rows-1: o.append(k+cols)
    if c>0: o.append(k-1)
    if c<cols-1: o.append(k+1)
    return o
sizes=[len(grid_n(k)) for k in range(K)]
print("grid neighbour counts: min %d max %d mean %.2f (corners 2, edges 3, interior 4)" % (min(sizes), max(sizes), np.mean(sizes)))
# (3) fresh 20-seed medians and |r| per estimator, spacing vs count
X, Xz, y = som_lab.load_iris()
D=np.sqrt(((Xz[:,None,:]-Xz[None,:,:])**2).sum(-1)); np.fill_diagonal(D,np.inf)
d3=np.sort(D,axis=1)[:,2]
def fit(x,yv):
    x=np.asarray(x,float); yv=np.asarray(yv,float); dx=x-x.mean(); dy=yv-yv.mean()
    return (dx*dy).sum()/(dx*dx).sum(), (dx*dy).sum()/np.sqrt((dx*dx).sum()*(dy*dy).sum())
acc={}
for s in range(20):
    W,_=som_lab.train_som(Xz, seed=s); nd=som_lab.node_species(Xz,W,y)
    cnt=np.bincount(nd,minlength=K).astype(float); md3=np.bincount(nd,weights=d3,minlength=K)/np.maximum(cnt,1); occ=cnt>0
    WD=np.sqrt(((W[:,None,:]-W[None,:,:])**2).sum(-1)); np.fill_diagonal(WD,np.inf); srt=np.sort(WD,axis=1)
    sp={'grid':np.array([np.mean([np.linalg.norm(W[k]-W[j]) for j in grid_n(k)]) for k in range(K)]),
        'min':srt[:,0],'k3':srt[:,:3].mean(1),'k5':srt[:,:5].mean(1),'k10':srt[:,:10].mean(1)}
    lg=np.log(md3[occ])
    for k,v in sp.items():
        b,r=fit(lg,np.log(v[occ])); acc.setdefault(k,[]).append((b,r))
    for rad in (0.4,0.8):
        c=(WD<rad).sum(1).astype(float)[occ]
        b,r=fit(lg,np.log(np.maximum(c,0.5))); acc.setdefault('cnt%.1f'%rad,[]).append((-b,-r))
print("estimator  med_slope  med|r|  min_r  max_r  #corr>0.5  #in[0.5,0.8]")
for k in ['grid','k10','k5','k3','min','cnt0.4','cnt0.8']:
    a=np.array(acc[k])
    print("%-7s  %+7.3f  %6.3f  %6.3f %6.3f  %2d/20  %2d/20" % (k, np.median(a[:,0]), np.median(np.abs(a[:,1])), a[:,1].min(), a[:,1].max(), (a[:,1]>0.5).sum(), ((a[:,0]>=0.5)&(a[:,0]<=0.8)).sum()))