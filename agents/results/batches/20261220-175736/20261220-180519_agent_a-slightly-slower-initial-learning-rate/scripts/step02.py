import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

for tag, alpha in [("base0.5",(0.5,0.01)), ("slow0.3",(0.3,0.01)), ("slow0.3_prop",(0.3,0.006))]:
    seeds = range(10,20)
    qe, te, pu = [], [], []
    for s in seeds:
        W,_ = som_lab.train_som(Xz, alpha=alpha, seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        qe.append(ev['qe']); te.append(ev['te']); pu.append(ev['purity'])
    qe=np.array(qe); te=np.array(te); pu=np.array(pu)
    print(tag, "QE mean=%.4f sd=%.4f TE mean=%.4f purity mean=%.4f min=%.4f" %
          (qe.mean(), qe.std(ddof=1), te.mean(), pu.mean(), pu.min()))

# pooled seeds 0-19 for main comparison
q0=[];q1=[];p0=[];p1=[];t0=[];t1=[]
for s in range(20):
    W,_ = som_lab.train_som(Xz, alpha=(0.5,0.01), seed=s)
    e = som_lab.evaluate(Xz,W,y,8,5); q0.append(e['qe']); t0.append(e['te']); p0.append(e['purity'])
    W,_ = som_lab.train_som(Xz, alpha=(0.3,0.01), seed=s)
    e = som_lab.evaluate(Xz,W,y,8,5); q1.append(e['qe']); t1.append(e['te']); p1.append(e['purity'])
q0=np.array(q0); q1=np.array(q1); p0=np.array(p0); p1=np.array(p1)
d=q1-q0
print("pooled 20 seeds: QE base=%.4f slow=%.4f diff=%.4f sd=%.4f lower:%d/20" % (q0.mean(), q1.mean(), d.mean(), d.std(ddof=1), (d<0).sum()))
print("pooled purity base=%.4f slow=%.4f diff=%.5f higher:%d/20; slow seeds purity<0.96: %s" %
      (p0.mean(), p1.mean(), (p1-p0).mean(), (p1>p0).sum(), [s for s in range(20) if p1[s]<0.96]))