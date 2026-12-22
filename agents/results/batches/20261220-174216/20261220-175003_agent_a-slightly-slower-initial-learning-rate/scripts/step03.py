import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(30))
qe_b, qe_s, pu_b, pu_s, te_b, te_s = [],[],[],[],[],[]
for s in seeds:
    W,_ = som_lab.train_som(Xz, alpha=(0.5,0.01), seed=s); e=som_lab.evaluate(Xz,W,y,8,5)
    qe_b.append(e["qe"]); pu_b.append(e["purity"]); te_b.append(e["te"])
    W,_ = som_lab.train_som(Xz, alpha=(0.3,0.01), seed=s); e=som_lab.evaluate(Xz,W,y,8,5)
    qe_s.append(e["qe"]); pu_s.append(e["purity"]); te_s.append(e["te"])
qe_b=np.array(qe_b); qe_s=np.array(qe_s); d=qe_s-qe_b
print("30 seeds: QE base mean %.4f, slow mean %.4f, diff mean %+.4f, slow lower on %d/30"%(qe_b.mean(), qe_s.mean(), d.mean(), (d<0).sum()))
pu_b=np.array(pu_b); pu_s=np.array(pu_s)
print("purity base mean %.4f, slow mean %.4f; slow purity<0.96 on %d/30"%(pu_b.mean(), pu_s.mean(), (pu_s<0.96).sum()))
print("slow seeds with QE<0.3706: %d/30"%(qe_s<0.3706).sum())
print("TE base mean %.4f, slow mean %.4f"%(np.mean(te_b), np.mean(te_s)))