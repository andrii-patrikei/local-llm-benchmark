import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds=list(range(42,62))
nd=[]; nq=[]; nt=[]
for s in seeds:
    Wd,_=som_lab.train_som(Xz, seed=s, init="data")
    Wn,_=som_lab.train_som(Xz, seed=s, init="normal")
    ed=som_lab.evaluate(Xz,Wd,y,8,5); en=som_lab.evaluate(Xz,Wn,y,8,5)
    nd.append(en['nodes_used']-ed['nodes_used']); nq.append(en['qe']-ed['qe']); nt.append(en['te']-ed['te'])
    if not np.array_equal(Wd,Wn): print("seed",s,"weights DIFFER, max diff %.2e"%np.abs(Wd-Wn).max())
print("20 seeds: nodes_used diffs all zero?", all(d==0 for d in nd), "max|dQE|=%.2e"%max(abs(x) for x in nq), "max|dTE|=%.2e"%max(abs(x) for x in nt))
# does init_scale matter at all in any setting? 10 seeds, steps=300, big scales
seeds2=list(range(500,510))
for sc in [0.05,1.0,3.0]:
    nu=[];qe=[]
    for s in seeds2:
        W,_=som_lab.train_som(Xz, seed=s, steps=300, init="normal", init_scale=sc)
        e=som_lab.evaluate(Xz,W,y,8,5); nu.append(e['nodes_used']); qe.append(e['qe'])
    print("steps=300 normal scale=%.2f nodes_used=%s mean=%.1f QE=%.4f"%(sc,nu,np.mean(nu),np.mean(qe)))
nu=[];qe=[]
for s in seeds2:
    W,_=som_lab.train_som(Xz, seed=s, steps=300, init="data")
    e=som_lab.evaluate(Xz,W,y,8,5); nu.append(e['nodes_used']); qe.append(e['qe'])
print("steps=300 data       nodes_used=%s mean=%.1f QE=%.4f"%(nu,np.mean(nu),np.mean(qe)))