# first way: oscillator basis, split by the symmetry of the square
import numpy as np, scipy.linalg as sl, time
def ops(N,w):
    n=np.arange(N+4); a=np.diag(np.sqrt(n[1:]),1); x=(a+a.T)/np.sqrt(2*w); d=a-a.T
    return ((-w/2*(d@d))/2)[:N,:N],(x@x)[:N,:N]
def levels(N,w,k=40):
    T,X=ops(N,w); out=[]
    def block(I,sign):
        i,j=np.array(I).T
        def M(i1,j1,i2,j2): return T[np.ix_(i1,i2)]*(j1[:,None]==j2)+T[np.ix_(j1,j2)]*(i1[:,None]==i2)+X[np.ix_(i1,i2)]*X[np.ix_(j1,j2)]/2
        H=M(i,j,i,j)
        if sign:
            c=np.where(i==j,1/np.sqrt(2),1.0); H=(H+sign*M(i,j,j,i))*c[:,None]*c
        return sl.eigh(H,eigvals_only=True,subset_by_index=[0,k-1],check_finite=False)
    for p in (0,1):
        for s in (1,-1):
            out+=[(e,1) for e in block([(i,j) for i in range(p,N,2) for j in range(p,i+1,2) if i+j<N and (s==1 or i!=j)],s)]
    out+=[(e,2) for e in block([(i,j) for i in range(0,N,2) for j in range(1,N,2) if i+j<N],0)]
    return sorted(out)
if __name__=="__main__":
    for N,w in ((220,.7),(220,1.0),(260,.8)):
        t=time.time(); A=levels(N,w); L=np.array([e for e,m in A for _ in range(m)]); print(N,w,L[[0,1,3,9,19,29,39,49]].round(9),round(time.time()-t),flush=True)
