import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

def run_range(seeds):
    rows = []
    for s in seeds:
        W, _ = som_lab.train_som(Xz, seed=s)
        m = som_lab.evaluate(Xz, W, y, 8, 5)
        rows.append((s, m["nodes_used"], m["te"]))
    return rows

def betainc_p(r, n):  # reuse from step02 by re-deriving quickly
    from math import lgamma, exp
    def betacf(a,b,x):
        MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
        qab, qap, qam = a+b, a+1.0, a-1.0
        c, d = 1.0, 1.0-qab*x/qap
        if abs(d)<FPMIN: d=FPMIN
        d=1.0/d; h=d
        for m_ in range(1,MAXIT+1):
            mm=2*m_
            aa=m_*(b-m_)*x/((qam+mm)*(a+mm))
            d=1.0+aa*d; c=1.0+aa/c
            if abs(d)<FPMIN: d=FPMIN
            if abs(c)<FPMIN: c=FPMIN
            d=1.0/d; h*=d*c
            aa=-(a+m_)*(qab+m_)*x/((a+mm)*(qap+mm))
            d=1.0+aa*d; c=1.0+aa/c
            if abs(d)<FPMIN: d=FPMIN
            if abs(c)<FPMIN: c=FPMIN
            d=1.0/d; de=d*c; h*=de
            if abs(de-1.0)<EPS: break
        return h
    df=n-2
    t=r*np.sqrt(df/(1-r*r))
    if x:=df/(df+t*t):
        lb=lgamma(df/2)+lgamma(0.5)-lgamma(df/2+0.5)
        front=exp(lb+df/2*np.log(x)+0.5*np.log1p(-x))
        val = front*betacf(df/2,0.5,x)/(df/2) if x<(df/2+1)/(df+1) else 1-front*betacf(0.5,df/2,1-x)/(0.5)*0
        if x>=(df/2+1)/(df+1):
            lb2=lgamma(df/2)+lgamma(0.5)-lgamma(df/2+0.5)
            val=1-exp(lb2+0.5*np.log1p(-x)+df/2*np.log(x))*betacf(0.5,df/2,1-x)/0.5
        return val
    return 0.0

rows2 = run_range(list(range(20,60)))
nu2 = np.array([r[1] for r in rows2], float)
te2 = np.array([r[2] for r in rows2])
r2 = float(np.corrcoef(nu2, te2)[0,1])
print("seeds 20-59 (n=40): nodes_used counts:", dict(zip(*np.unique(nu2, return_counts=True))))
print("TE mean %.4f max %.4f" % (te2.mean(), te2.max()))
print("Pearson r = %.4f, two-sided p = %.4f" % (r2, betainc_p(r2, 40)))

# combined 60 seeds
rows1 = run_range(list(range(20)))
nu = np.concatenate([np.array([r[1] for r in rows1],float), nu2])
te = np.concatenate([np.array([r[2] for r in rows1]), te2])
r60 = float(np.corrcoef(nu, te)[0,1])
print("combined seeds 0-59 (n=60): Pearson r = %.4f, p = %.4f" % (r60, betainc_p(r60, 60)))
# verify betainc_p against step02 value
print("check betainc_p(-0.1679, 20) =", round(betainc_p(-0.1679,20),4), "(step02 gave 0.4791)")