import numpy as np, som_lab
from som_lab import load_iris, train_som, evaluate, schedule
X, Xz, y = load_iris()

qa=np.load("tmp/qa.npy"); ta=np.load("tmp/ta.npy")
qb=np.load("tmp/qb.npy"); tb=np.load("tmp/tb.npy")
qc=np.load("tmp/qc.npy"); tc=np.load("tmp/tc.npy")
qd=np.load("tmp/qd.npy"); td=np.load("tmp/td.npy")
qe_=np.load("tmp/qe.npy") if False else None
# (e) arrays weren't saved; recompute (e) quickly
qe_=np.empty(25); te_=np.empty(25)
for s in range(25):
    W,_=train_som(Xz, alpha=(0.5,0.05), sigma=(3.0,0.5), seed=s)
    ev=evaluate(Xz,W,y,8,5); qe_[s]=ev["qe"]; te_[s]=ev["te"]
print("(e) QE mean %.4f TE mean %.4f (recomputed)" % (qe_.mean(), te_.mean()))
for nm,q,t in [("c",qc,tc),("d",qd,td),("e",qe_,te_)]:
    print("(%s) vs (a): dQE mean %+.4f sd %.4f | dTE mean %+.4f sd %.4f | TE better in %d/25"
          % (nm,(q-qa).mean(),(q-qa).std(),(t-ta).mean(),(t-ta).std(),(t<ta).sum()))

# extend borderline settings (a),(d) to seeds 25..49
def run_many(alpha,sigma,seeds):
    q=np.empty(len(seeds)); t=np.empty(len(seeds))
    for i,s in enumerate(seeds):
        W,_=train_som(Xz,alpha=alpha,sigma=sigma,seed=s)
        ev=evaluate(Xz,W,y,8,5); q[i]=ev["qe"]; t[i]=ev["te"]
    return q,t
extra_seeds=list(range(25,50))
qa2,ta2=run_many((0.5,0.01),(3.0,0.5),extra_seeds)
qd2,td2=run_many((0.5,0.02),(3.0,0.75),extra_seeds)
qa50=np.concatenate([qa,qa2]); ta50=np.concatenate([ta,ta2])
qd50=np.concatenate([qd,qd2]); td50=np.concatenate([td,td2])
print("50 seeds: (a) QE %.4f TE %.4f | (d) QE %.4f TE %.4f" %
      (qa50.mean(),ta50.mean(),qd50.mean(),td50.mean()))
print("(d) TE <=0.008 in %d/50 seeds; (d) QE <=0.39 in %d/50" % ((td50<=0.008).sum(),(qd50<=0.39).sum()))
np.save("tmp/qa50.npy",qa50); np.save("tmp/ta50.npy",ta50)
np.save("tmp/qd50.npy",qd50); np.save("tmp/td50.npy",td50)
np.save("tmp/qe.npy",qe_); np.save("tmp/te.npy",te_)