import numpy as np, som_lab
from math import lgamma, exp

def betacf(a,b,x):
    MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
    qab, qap, qam = a+b, a+1.0, a-1.0
    c, d = 1.0, 1.0-qab*x/qap
    if abs(d) < FPMIN: d = FPMIN
    d = 1.0/d; h = d
    for m_ in range(1, MAXIT+1):
        mm = 2*m_
        aa = m_*(b-m_)*x/((qam+mm)*(a+mm))
        d = 1.0+aa*d
        if abs(d) < FPMIN: d = FPMIN
        c = 1.0+aa/c
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0/d; h *= d*c
        aa = -(a+m_)*(qab+m_)*x/((a+mm)*(qap+mm))
        d = 1.0+aa*d
        if abs(d) < FPMIN: d = FPMIN
        c = 1.0+aa/c
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0/d; de = d*c; h *= de
        if abs(de-1.0) < EPS: break
    return h

def pearson_p(r, n):
    if abs(r) >= 1: return 0.0
    df = n-2
    t = r*np.sqrt(df/(1-r*r))
    return betainc(df/2, 0.5, df/(df+t*t))

def betainc(a,b,x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lbeta = lgamma(a+b)-lgamma(a)-lgamma(b)
    front = exp(lbeta + a*np.log(x) + b*np.log1p(-x))
    if x < (a+1)/(a+b+2):
        return front*betacf(a,b,x)/a
    return 1.0 - exp(lbeta + b*np.log1p(-x) + a*np.log(x))*betacf(b,a,1-x)/b

# sanity again
assert abs(pearson_p(0.4438,20)-0.05) < 0.001 and abs(pearson_p(-0.1679,20)-0.4791) < 0.001
print("sanity ok")

X, Xz, y = som_lab.load_iris()
def run_range(seeds):
    out = []
    for s in seeds:
        W, _ = som_lab.train_som(Xz, seed=s)
        m = som_lab.evaluate(Xz, W, y, 8, 5)
        out.append((m["nodes_used"], m["te"], m["qe"]))
    return out

all60 = run_range(list(range(60)))
nu = np.array([a[0] for a in all60], float)
te = np.array([a[1] for a in all60])
qe = np.array([a[2] for a in all60])
for name, sl in [("seeds 0-19", slice(0,20)), ("seeds 20-59", slice(20,60)), ("all 0-59", slice(0,60))]:
    r_ = float(np.corrcoef(nu[sl], te[sl])[0,1]); n = int(np.sum(np.arange(60)[sl]>=0) if name!="all 0-59" else 60)
    n = 20 if name!="all 0-59" else 60
    print(f"{name}: r={r_:+.4f}, two-sided p={pearson_p(r_, n):.4f}")

# side effects / other metrics on same runs: TE mean, nodes spread
print("nodes_used overall counts:", dict(zip(*[a.tolist() for a in np.unique(nu, return_counts=True)])))
print("QE mean %.4f, TE mean %.4f" % (qe.mean(), te.mean()))
# does QE correlate with TE (sanity, not hypothesis)?
print("QE vs TE r =", round(float(np.corrcoef(qe, te)[0,1]),4))