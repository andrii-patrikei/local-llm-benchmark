import numpy as np, som_lab
from som_lab import load_iris, train_som, schedule
X, Xz, y = load_iris()

def train_custom(Xz, alpha, sigma, seed, steps=10000, rows=8, cols=5, record_tail=True):
    n=len(Xz)
    rng=np.random.default_rng(seed)
    init_rows=rng.integers(0,n,size=rows*cols)
    sample_idx=rng.integers(0,n,size=steps)
    W0=Xz[init_rows].astype(float)
    W=W0.copy()
    r=np.repeat(np.arange(rows),cols).astype(float)
    c=np.tile(np.arange(cols),rows).astype(float)
    tail_norms=[]
    for t in range(steps):
        a,s=schedule(t,steps,alpha,sigma)
        x=Xz[sample_idx[t]]
        d2=((W-x)**2).sum(axis=1)
        bmu=int(np.argmin(d2))
        dr=r-bmu//cols; dc=c-bmu%cols
        h=np.exp(-(dr**2+dc**2)/(2.0*s**2))
        dW=a*h[:,None]*(x-W)
        W+=dW
        if record_tail and t>=steps-1000:
            tail_norms.append(np.abs(dW).max())
    return W, np.array(tail_norms)

# equivalence check vs som_lab
for alpha,sigma in [((0.5,0.01),(3.0,0.5)), ((0.5,0.01),(3.0,1.0))]:
    W_lab,_=train_som(Xz,alpha=alpha,sigma=sigma,seed=42)
    W_c,_=train_custom(Xz,alpha,sigma,42)
    print("equal:", np.array_equal(W_lab,W_c), alpha, sigma)

# tail movement: max |dW| per step over last 1000 steps, and total movement proxy
for name,alpha,sigma in [("a",(0.5,0.01),(3.0,0.5)),("b",(0.5,0.01),(3.0,1.0))]:
    tail=[]
    for s in range(10):
        _,tn=train_custom(Xz,alpha,sigma,s)
        tail.append(tn.mean())
    tail=np.array(tail)
    a_end,s_end=schedule(9999,10000,alpha,sigma)
    print("(%s) tail alpha=%.4f sigma_end=%.2f | mean max|dW| last1000 steps: %.5f (sd %.5f, 10 seeds)"
          % (name,a_end,s_end,tail.mean(),tail.std()))