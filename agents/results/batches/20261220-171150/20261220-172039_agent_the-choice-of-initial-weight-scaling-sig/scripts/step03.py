import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
# are weights literally identical?
Wa,_ = som_lab.train_som(Xz, seed=42, init="data")
Wn,_ = som_lab.train_som(Xz, seed=42, init="normal")
print("W0 equal?", np.allclose(Wa, Wn, atol=1e-12), "max|dW0|=%.4f"%np.max(np.abs(Wa-Wn)))
print("final W equal?", np.array_equal(Wa,Wn), "max|dW|=%.3e"%np.max(np.abs(Wa-Wn)))
print("W0 normal std=%.4f (init_scale=0.05)"%Wn.std())
# init_scale sweep, 5 seeds each
seeds=list(range(200,205))
for sc in [0.05,0.2,0.5,1.0,2.0]:
    nu=[];qe=[];te=[]
    for s in seeds:
        W,_=som_lab.train_som(Xz, seed=s, init="normal", init_scale=sc)
        e=som_lab.evaluate(Xz,W,y,8,5)
        nu.append(e['nodes_used']); qe.append(e['qe']); te.append(e['te'])
    print("scale %.2f  nodes_used %s mean=%.1f  QE=%.4f  TE=%.4f"%(sc,nu,np.mean(nu),np.mean(qe),np.mean(te)))