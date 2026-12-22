import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
corners = {(0,0),(0,cols-1),(rows-1,0),(rows-1,cols-1)}

def proj_simplex(v):
    u=np.sort(v)[::-1]; css=np.cumsum(u)-1; ind=np.arange(len(v))
    cond=u-css/(ind+1)>0
    rho=int(ind[cond][-1]) if cond.any() else 0
    theta=css[rho]/(rho+1) if cond.any() else v.mean()
    return np.maximum(v-theta,0)

def hull_resid(p, S, iters=30000):   # S (n_feat, n_pts); min ||S lam - p||, lam in simplex
    n=S.shape[1]; lam=np.full(n,1.0/n); L=2*np.linalg.norm(S,2)**2
    for _ in range(iters):
        g=-2.0*S.T@(S@lam-p); lam=proj_simplex(lam-g/L)
    return float(np.linalg.norm(S@lam-p))

# validate on triangle
S=np.array([[0.,2.,0.],[0.,0.,2.]])
print("triangle: inside(1,1)=%.2e outside(2,2)=%.4f vertex(0,0)=%.2e"%(
    hull_resid(np.array([1.,1.]),S,5000), hull_resid(np.array([2.,2.]),S,5000), hull_resid(np.array([0.,0.]),S,5000)))

tot_un=tot_out=tot_b=tot_c=0; bfs=[]; rats=[]; valid=[]
for s in range(15):
    W,_=som_lab.train_som(Xz,rows=rows,cols=cols,seed=s)
    d2=som_lab.distances(Xz,W); assign=np.argmin(d2,axis=1)
    used=np.unique(assign); unused=np.setdiff1d(np.arange(40),used); Su=W[used]
    r=unused//cols; c=unused%cols
    bnd=((r==0)|(r==rows-1)|(c==0)|(c==cols-1))
    cen=W.mean(axis=0)
    ratio=np.linalg.norm(W[unused]-cen,axis=1).mean()/np.linalg.norm(W[used]-cen,axis=1).mean()
    outs=[hull_resid(W[k],Su,8000) for k in unused]
    vres=hull_resid(W[used[0]],Su,8000)   # must be ~0 (a used node is in the hull)
    valid.append(vres)
    tot_un+=len(unused); tot_out+=int(sum(1 for v in outs if v>1e-3)); tot_b+=int(bnd.sum())
    tot_c+=sum(1 for i,k in enumerate(unused) if (int(r[i]),int(c[i])) in corners)
    bfs.append(bnd.mean()); rats.append(ratio)
    print("seed %2d n_un=%d bnd=%d ratio=%.2f outside4D=%d/%d corners=%d (selfcheck resid %.1e)"%(
        s,len(unused),bnd.sum(),ratio,sum(1 for v in outs if v>1e-3),len(unused),
        sum(1 for i,k in enumerate(unused) if (int(r[i]),int(c[i])) in corners), vres))
bfs=np.array(bfs); rats=np.array(rats)
print("mean boundary frac %.3f; seeds>=0.80: %d/15; pooled %d/%d"%(bfs.mean(),(bfs>=0.8).sum(),tot_b,tot_un))
print("mean dist-ratio %.3f; seeds>=1.2: %d/15"%(rats.mean(),(rats>=1.2).sum()))
print("pooled corners %d/%d; outside 4D hull %d/%d"%(tot_c,tot_un,tot_out,tot_un))
