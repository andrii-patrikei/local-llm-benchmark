import numpy as np
def proj_simplex(v):
    u=np.sort(v)[::-1]; css=np.cumsum(u)-1; ind=np.arange(len(v))
    cond=u-css/(ind+1)>0; rho=ind[cond][-1]; theta=css[cond][-1]/(rho+1)
    return np.maximum(v-theta,0)
# validate proj_simplex
print("proj_simplex([1,2,3]) =", np.round(proj_simplex(np.array([1.,2.,3.])),4), "sum", proj_simplex(np.array([1.,2.,3.])).sum())
# tiny hull example: S = (0,0),(2,0),(0,2); p=(1,1) inside, p=(2,2) outside
S=np.array([[0.,0.],[2.,0.],[0.,2.]]).T  # columns are points
def resid(p,S,iters=20000):
    n=S.shape[1]; lam=np.full(n,1/n); z=lam.copy(); tk=1.0
    L=2*np.linalg.norm(S,2)**2
    for k in range(iters):
        g=-2.0*S@(S.T@z-p); ln=proj_simplex(z-g/L); t=(1+np.sqrt(1+4*tk*tk))/2
        z=ln+((tk-1)/t)*(ln-lam); lam,tk=ln,t
    return float(np.linalg.norm(S.T@lam-p))
print("inside(1,1):", resid(np.array([1.,1.]),S), " outside(2,2):", resid(np.array([2.,2.]),S))
print("vertex(0,0):", resid(np.array([0.,0.]),S))
