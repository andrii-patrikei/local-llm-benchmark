import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(100,110))
res = {}
for init in ["data","normal"]:
    rows=[]
    for s in seeds:
        W,_ = som_lab.train_som(Xz, seed=s, init=init)
        e = som_lab.evaluate(Xz, W, y, 8, 5)
        rows.append(e)
    res[init]=rows
for init in ["data","normal"]:
    nu=[e['nodes_used'] for e in res[init]]
    print(init, "nodes_used:", nu, "mean=%.3f"%np.mean(nu), "sd=%.3f"%np.std(nu,ddof=1))
    print("   QE mean=%.4f"%np.mean([e['qe'] for e in res[init]]),
          "TE mean=%.4f"%np.mean([e['te'] for e in res[init]]),
          "purity mean=%.4f"%np.mean([e['purity'] for e in res[init]]))
d=[a['nodes_used']-b['nodes_used'] for a,b in zip(res['normal'],res['data'])]
print("per-seed diff normal-data:", d, "mean=%.3f"%np.mean(d), "wins:", sum(x>0 for x in d), "ties:", sum(x==0 for x in d), "losses:", sum(x<0 for x in d))