import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(20)) + list(range(40,50))
te = {0.5:[], 0.7:[]}; qe = {0.5:[], 0.7:[]}
for a0 in (0.5,0.7):
    for s in seeds:
        W,_ = som_lab.train_som(Xz, alpha=(a0,0.01), seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        te[a0].append(ev['te']); qe[a0].append(ev['qe'])
t5=np.array(te[0.5]); t7=np.array(te[0.7]); d=t7-t5
print("30 seeds: meanTE 0.5=%.4f  0.7=%.4f | meanQE 0.5=%.4f 0.7=%.4f" % (t5.mean(), t7.mean(), np.mean(qe[0.5]), np.mean(qe[0.7])))
print("paired dTE mean=%+.4f sd=%.4f se=%.4f | higher=%d lower=%d equal=%d" % (d.mean(), d.std(ddof=1), d.std(ddof=1)/np.sqrt(len(d)), (d>0).sum(), (d<0).sum(), (d==0).sum()))
# 6-seed windows
wins = [list(range(6)), list(range(10,16)), list(range(20,26)), list(range(40,46)), [42]+list(range(1,6)), list(range(44,50))]
for w in wins:
    idx=[seeds.index(s) for s in w]
    print(f"window {w}: meanTE@0.5={t5[idx].mean():.4f}  meanTE@0.7={t7[idx].mean():.4f}  d={d[idx].mean():+.4f} (sd {d[idx].std(ddof=1):.4f}) higher={int((d[idx]>0).sum())}")
# how many of the 30 seeds have TE@0.7 above 0.0267
print("seeds with TE@0.7 > 0.0267:", int((t7>0.0267).sum()), " TE@0.5 > 0.0267:", int((t5>0.0267).sum()))