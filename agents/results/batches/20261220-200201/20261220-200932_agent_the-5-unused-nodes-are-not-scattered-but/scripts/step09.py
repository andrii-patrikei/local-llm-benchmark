import numpy as np
def proj_simplex(v):
    u=np.sort(v)[::-1]; css=np.cumsum(u)-1; ind=np.arange(len(v))
    cond=u-css/(ind+1)>0; rho=ind[cond][-1]; theta=css[cond][-1]/(rho+1)
    return np.maximum(v-theta,0)
def resid(p,S,iters=20000):   # S: (n_features, n_points) columns = points
    n=S.shape[1]; lam=np.full(n,1/n); z=lam.copy(); tk=1.0
    L=2*np.linalg.norm(S,2)**2
    for k in range(iters):
        g=-2.0*S.T@(S@z-p); ln=proj_simplex(z-g/L); t=(1+np.sqrt(1+4*tk*tk))/2
        z=ln+((tk-1)/t)*(ln-lam); lam,tk=ln,t
    return float(np.linalg.norm(S@lam-p))
S=np.array([[0.,0.],[2.,0.],[0.,2.]]).T  # points (0,0),(2,0),(0,2) as columns? check
S=np.array([[0.,2.,0.],[0.,0.,2.]]).T     # rows=features -> shape (2,3)
print("S shape", S.shape, "cols", S.T)
print("inside(1,1): %.2e  outside(2,2): %.4f  vertex(0,0): %.2e"%(
    resid(np.array([1.,1.]),S), resid(np.array([2.,2.]),S), resid(np.array([0.,0.]),S)))
