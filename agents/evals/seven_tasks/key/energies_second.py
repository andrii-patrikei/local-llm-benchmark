# second way: a grid. x = c sinh(u), wave function f = psi * sqrt(x'(u)), sinc derivatives in u, one quadrant with even or odd functions
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, time
o_=[0]
def levels(n,umax,c,m,k=30):
    h=umax/n; out=[]
    j=np.arange(-n,n)+.5; d=j[:,None]-j; D2=np.where(d==0,-np.pi**2/3,-2*(-1.0)**np.round(d)/np.where(d==0,1,d)**2)/h**2
    u=j*h; g=c*np.cosh(u); 
    G=1/g**2; S=1/np.cosh(u)**2; G2=(4*S-6*S*S)/c**2; x1,x2_=g,c*np.sinh(u)
    K=-.25*(D2*G+G[:,None]*D2)+np.diag(.25*G2+x1/(4*x1**3)-.625*x2_**2/x1**4)
    x=c*np.sinh(u); I=n+np.arange(n); J=n-1-np.arange(n)
    Ks=[K[np.ix_(I,I)]+s*K[np.ix_(I,J)] for s in (1,-1)]; x2=x[I]**2
    for a in (0,1):
        for b in (0,1):
            if (a,b)==(1,0): continue
            Ka,Kb=Ks[a],Ks[b]
            # invert (H + s) by fast solve in the eigenbasis is not possible with x^2y^2: contracted basis in y for every x (adiabatic)
            Y=[]; E=[]
            for i in range(n):
                e,v=np.linalg.eigh(Kb+np.diag(x2[i]*x2/2)); t=max(1,int((e<m).sum())); E.append(e[:t]); Y.append(v[:,:t])
            o=np.cumsum([0]+[len(e) for e in E]); o_[0]=o[-1]; H=np.empty((o[-1],o[-1]))
            for i in range(n):
                for q in range(n): H[o[i]:o[i+1],o[q]:o[q+1]]=Ka[i,q]*(Y[i].T@Y[q])
            H[np.diag_indices(o[-1])]+=np.concatenate(E)
            import scipy.linalg as sl
            w=sl.eigh(H,eigvals_only=True,subset_by_index=[0,k-1],check_finite=False,overwrite_a=True)
            out+=[(e,2 if a!=b else 1) for e in w]
    return sorted(out)
if __name__=="__main__":
    for n,um,c,m in ((70,3.4,1.2,60),(90,3.4,1.2,90),(100,3.6,1.2,90)):
        t=time.time(); A=levels(n,um,c,m); L=np.array([e for e,m in A for _ in range(m)]); print(n,um,m,o_[0],L[[0,1,3,9,19,29,39,49]].round(9),round(time.time()-t),flush=True)
