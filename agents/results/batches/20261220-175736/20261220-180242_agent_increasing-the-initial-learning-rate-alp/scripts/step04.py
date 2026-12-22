from som_lab import load_iris, train_som, evaluate
import numpy as np
X, Xz, y = load_iris()

def run(seed, alpha):
    W, _ = train_som(Xz, alpha=alpha, seed=seed)
    return evaluate(Xz, W, y, 8, 5)

# second, independent set of 6 seeds (not 0-5)
seeds = list(range(100,106))
te_b=[]; te_a=[]
for s in seeds:
    te_b.append(run(s,(0.5,0.01))['te'])
    te_a.append(run(s,(0.7,0.01))['te'])
te_b=np.array(te_b); te_a=np.array(te_a)
d=te_a-te_b
print("seeds 100-105: TE baseline", np.round(te_b,4), "alpha0.7", np.round(te_a,4))
print("means:", round(te_b.mean(),4), round(te_a.mean(),4), "diff:", round(d.mean(),4), "sd:", round(d.std(ddof=1),4))
print("#higher:", int((d>0).sum()), "#lower:", int((d<0).sum()), "#equal:", int((d==0).sum()))
print("alpha0.7 mean > 0.0267?", te_a.mean()>0.0267)

# combined 30-seed significance
seeds30=list(range(30))
d30=[]; qe30=[]
for s in seeds30:
    rb=run(s,(0.5,0.01)); ra=run(s,(0.7,0.01))
    d30.append(ra['te']-rb['te']); qe30.append((ra['qe'],rb['qe']))
d30=np.array(d30)
print("30 seeds: mean diff", round(d30.mean(),4), "SE", round(d30.std(ddof=1)/np.sqrt(30),4), "t", round(d30.mean()/(d30.std(ddof=1)/np.sqrt(30)),2))
qe=np.array(qe30)
print("mean QE baseline", round(qe[:,1].mean(),4), "alpha0.7", round(qe[:,0].mean(),4))