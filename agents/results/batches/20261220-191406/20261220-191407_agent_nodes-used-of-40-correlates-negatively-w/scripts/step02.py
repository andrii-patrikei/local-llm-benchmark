import numpy as np, som_lab
from math import lgamma, exp

# --- baseline check
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
m = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in m.items()})
assert round(m["qe"],4)==0.3706 and round(m["te"],4)==0.0267 and m["nodes_used"]==35

# --- p-value for Pearson r (two-sided), via t distribution and incomplete beta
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

def betainc(a,b,x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lbeta = lgamma(a+b)-lgamma(a)-lgamma(b)
    front = exp(lbeta + a*np.log(x) + b*np.log1p(-x))
    if x < (a+1)/(a+b+2):
        return front*betacf(a,b,x)/a
    return 1.0 - exp(lbeta + b*np.log1p(-x) + a*np.log(x))*betacf(b,a,1-x)/b

def pearson_p(r, n):
    df = n-2
    if abs(r) >= 1: return 0.0
    t = r*np.sqrt(df/(1-r*r))
    return betainc(df/2, 0.5, df/(df+t*t))  # two-sided

# sanity: known values
print("sanity r=0 p=", round(pearson_p(0.0,20),4), "| r=0.4438,n=20 p=", round(pearson_p(0.4438,20),4),
      "| r=0.5,n=30 p=", round(pearson_p(0.5,30),6))

def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0,1]), pearson_p(float(np.corrcoef(ra, rb)[0,1]), len(a))

def run_range(seeds):
    rows = []
    for s in seeds:
        W, _ = som_lab.train_som(Xz, seed=s)
        m = som_lab.evaluate(Xz, W, y, 8, 5)
        rows.append((s, m["nodes_used"], m["te"], m["qe"]))
    return rows

rows = run_range(list(range(20)))
print("\nseed  nodes  TE      QE")
for s,nu,te,qe in rows:
    print(f"{s:4d} {nu:5d}  {te:.4f}  {qe:.4f}")

nu = np.array([r[1] for r in rows], float)
te = np.array([r[2] for r in rows])
qe = np.array([r[3] for r in rows])
r_pt = float(np.corrcoef(nu, te)[0,1])
p_pt = pearson_p(r_pt, 20)
r_sp, p_sp = spearman(nu, te)
print(f"\nseeds 0-19 (n=20): nodes_used range {nu.min():.0f}-{nu.max():.0f}, mean {nu.mean():.2f}")
print(f"TE range {te.min():.4f}-{te.max():.4f}, mean {te.mean():.4f}")
print(f"Pearson r = {r_pt:.4f}, two-sided p = {p_pt:.4f}")
print(f"Spearman r = {r_sp:.4f}, p = {p_sp:.4f}")
print(f"QE vs nodes_used Pearson r = {float(np.corrcoef(nu,qe)[0,1]):.4f}, p = {pearson_p(float(np.corrcoef(nu,qe)[0,1]),20):.4f}")
# critical r for p=0.05, n=20
print("critical |r| for p<0.05, n=20:", 2.100922/np.sqrt(2.100922**2+18))