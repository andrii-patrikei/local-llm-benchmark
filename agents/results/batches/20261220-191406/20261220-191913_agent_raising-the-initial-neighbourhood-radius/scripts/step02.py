import numpy as np, som_lab

def comps(nodes, rows, cols):
    nodes=set(nodes); seen=set(); c=0
    for n in nodes:
        if n in seen: continue
        c+=1; stack=[n]
        while stack:
            k=stack.pop()
            if k in seen: continue
            seen.add(k)
            r,k2=k//cols,k%cols
            for nb in ((r-1,k2),(r+1,k2),(r,k2-1),(r,k2+1)):
                if 0<=nb[0]<rows and 0<=nb[1]<cols:
                    kk=nb[0]*cols+nb[1]
                    if kk in nodes: stack.append(kk)
    return c

X, Xz, y = som_lab.load_iris()
vis = (y=="versicolor")

res={}
for sig in (3.0, 5.0):
    qe_l=[]; te_l=[]; nc_l=[]
    for s in range(20):
        W,_ = som_lab.train_som(Xz, sigma=(sig,0.5), seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        bmu = som_lab.node_species(Xz, W, y)
        nc = comps(sorted(set(bmu[vis].tolist())), 8, 5)
        qe_l.append(ev["qe"]); te_l.append(ev["te"]); nc_l.append(nc)
    res[sig]=(qe_l,te_l,nc_l)
    print(f"sigma_start={sig}: frac>1comp = {sum(c>1 for c in nc_l)}/20 = {np.mean(np.array(nc_l)>1):.2f}, "
          f"mean QE = {np.mean(qe_l):.4f}, mean TE = {np.mean(te_l):.4f}")
    print("  ncomp per seed:", nc_l)
    print("  QE per seed:", [round(q,4) for q in qe_l])

q3, t3, n3 = res[3.0]; q5, t5, n5 = res[5.0]
dqe = np.array(q5)-np.array(q3)
print("QE diff (5.0-3.0): mean %.4f, per-seed %s" % (dqe.mean(), np.round(dqe,4).tolist()))
print("QE higher under 5.0 in %d/20 seeds" % (dqe>0).sum())
print("frac split 3.0=%.2f vs 5.0=%.2f" % (np.mean(np.array(n3)>1), np.mean(np.array(n5)>1)))