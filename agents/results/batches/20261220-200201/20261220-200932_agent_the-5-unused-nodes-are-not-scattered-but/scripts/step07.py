import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5
corners = {(0,0),(0,cols-1),(rows-1,0),(rows-1,cols-1)}

def proj_simplex(v):
    u=np.sort(v)[::-1]; css=np.cumsum(u)-1
    ind=np.arange(len(v)); cond=u-css/(ind+1)>0
    rho=ind[cond][-1]; theta=css[cond][-1]/(rho+1)
    return np.maximum(v-theta,0)

def hull_resid(p,S,iters=5000):
    """min ||S lam - p||^2 s.t. lam in simplex, via FISTA."""
    n=S.shape[0]; lam=np.full(n,1.0/n); z=lam.copy(); tk=1.0
    L=np.linalg.norm(S,2)**2
    for k in range(iters):
        g=-2.0*S@(S.T@z-p)
        lam_new=proj_simplex(z-g/L)
        t=(1+np.sqrt(1+4*tk*tk))/2
        z=lam_new+((tk-1)/t)*(lam_new-lam)
        lam,tk=lam_new,t
    return float(np.linalg.norm(S.T@lam-p))

# validation: used nodes must give ~0
W,_=som_lab.train_som(Xz,rows=rows,cols=cols,seed=0)
d2=som_lab.distances(Xz,W); assign=np.argmin(d2,axis=1)
used=np.unique(assign); unused=np.setdiff1d(np.arange(40),used); Su=W[used]
ru=[hull_resid(W[k],Su,2000) for k in used[:8]]
print("validation used-node residuals:", np.round(ru,6))

tot_un=tot_out=tot_b=tot_c=0; bfs=[]; rats=[]
for s in range(15):
    W,_=som_lab.train_som(Xz,rows=rows,cols=cols,seed=s)
    d2=som_lab.distances(Xz,W); assign=np.argmin(d2,axis=1)
    used=np.unique(assign); unused=np.setdiff1d(np.arange(40),used); Su=W[used]
    r=unused//cols; c=unused%cols
    bnd=((r==0)|(r==rows-1)|(c==0)|(c==cols-1))
    cen=W.mean(axis=0)
    ratio=np.linalg.norm(W[unused]-cen,axis=1).mean()/np.linalg.norm(W[used]-cen,axis=1).mean()
    out=sum(1 for k in unused if hull_resid(W[k],Su,3000)>1e-4)
    cor=sum(1 for k in unused if (int(r[i]),int(c[i])) in corners)
    tot_un+=len(unused); tot_out+=out; tot_b+=int(bnd.sum()); tot_c+=cor
    bfs.append(bnd.mean()); rats.append(ratio)
    print("seed %2d n_un=%d bnd=%d ratio=%.2f outside4D=%d corners=%d"%(s,len(unused),bnd.sum(),ratio,out,cor))
bfs=np.array(bfs); rats=np.array(rats)
print("mean boundary frac %.3f  (seeds>=0.80: %d/15)"%(bfs.mean(),(bfs>=0.8).sum()))
print("mean dist ratio %.3f  (seeds>=1.2: %d/15)"%(rats.mean(),(rats>=1.2).sum()))
print("pooled boundary %d/%d=%.3f, corners %d/%d, outside4D %d/%d"%(tot_b,tot_un,tot_b/tot_un,tot_c,tot_un,tot_out,tot_un))
