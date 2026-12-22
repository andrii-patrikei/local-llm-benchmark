import numpy as np, time, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5; K = rows*cols
D = np.sqrt(((Xz[:,None,:]-Xz[None,:,:])**2).sum(-1)); np.fill_diagonal(D, np.inf)
Ds = np.sort(D, axis=1); d3 = Ds[:,2]; d5 = Ds[:,4]
def grid_n(k):
    r,c = divmod(k, cols); o=[]
    if r>0: o.append(k-cols)
    if r<rows-1: o.append(k+cols)
    if c>0: o.append(k-1)
    if c<cols-1: o.append(k+1)
    return o
def fit(x, yv):
    x=np.asarray(x,float); yv=np.asarray(yv,float)
    dx=x-x.mean(); dy=yv-yv.mean()
    return (dx*dy).sum()/(dx*dx).sum(), (dx*dy).sum()/np.sqrt((dx*dx).sum()*(dy*dy).sum())

def node_measures(W):
    WD = np.sqrt(((W[:,None,:]-W[None,:,:])**2).sum(-1)); np.fill_diagonal(WD, np.inf)
    srt = np.sort(WD, axis=1)
    m = {}
    m['grid'] = np.array([np.mean([np.linalg.norm(W[k]-W[j]) for j in grid_n(k)]) for k in range(K)])
    m['min']  = srt[:,0]
    m['k3']   = srt[:,:3].mean(1)
    m['k5']   = srt[:,:5].mean(1)
    m['k10']  = srt[:,:10].mean(1)
    return m

seeds = list(range(20))
maps = [som_lab.train_som(Xz, seed=s)[0] for s in seeds]
nodes = [som_lab.node_species(Xz, W, y) for W in maps]
res = {}
for s, W, nd in zip(seeds, maps, nodes):
    cnt = np.bincount(nd, minlength=K).astype(float)
    md3 = np.bincount(nd, weights=d3, minlength=K)/np.maximum(cnt,1)
    md5 = np.bincount(nd, weights=d5, minlength=K)/np.maximum(cnt,1)
    nm = node_measures(W)
    occ = cnt>0
    # sample-level pairing: each sample vs its node's spacing
    for key, sp in nm.items():
        for lab, sd in (('d3', md3), ('d5', md5)):
            res.setdefault((key,lab,'node'), []).append(fit(np.log(sd[occ]), np.log(sp[occ])))
            res.setdefault((key,lab,'sample'), []).append(fit(np.log(d3 if lab=='d3' else d5), np.log(sp[nd])))
    res.setdefault(('grid','d3','corr_g_min'), []).append(np.corrcoef(np.log(nm['grid'][occ]), np.log(nm['min'][occ]))[0,1])
print("node-meas  sample  level   median_slope  mean_slope  mean_r  #r>0.5  #slope_in[0.5,0.8]  med_r")
for key in sorted(res):
    a = np.array(res[key])
    if a.ndim==1:
        print("%-9s corr(grid,min) over nodes: median %.3f mean %.3f" % (key[2], np.median(a), a.mean())); continue
    print("%-9s %-4s %-6s  %+.3f %+.3f  %+.3f  %2d/20  %2d/20  %+.3f" % (key[0],key[1],key[2], np.median(a[:,0]), a[:,0].mean(), a[:,1].mean(), (a[:,1]>0.5).sum(), ((a[:,0]>=0.5)&(a[:,0]<=0.8)).sum(), np.median(a[:,1])))
# spread of slopes across seeds for the two main variants
for key in [('grid','d3','node'), ('min','d3','node'), ('k3','d3','node'), ('k5','d3','node'), ('k10','d3','node')]:
    a=np.array(res[key]); print(key, "slope range %.3f..%.3f  r range %.3f..%.3f" % (a[:,0].min(), a[:,0].max(), a[:,1].min(), a[:,1].max()))