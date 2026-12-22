import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(40))
te = {0.5: [], 0.7: []}
for a0 in (0.5, 0.7):
    for s in seeds:
        W, _ = som_lab.train_som(Xz, alpha=(a0, 0.01), seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        te[a0].append(ev['te'])
t5 = np.array(te[0.5]); t7 = np.array(te[0.7]); d = t7 - t5
print("40 seeds (0-39): meanTE@0.5=%.4f @0.7=%.4f" % (t5.mean(), t7.mean()))
print("paired dTE: mean=%+.4f sd=%.4f se=%.4f | higher=%d lower=%d equal=%d" %
      (d.mean(), d.std(ddof=1), d.std(ddof=1)/np.sqrt(len(d)), (d>0).sum(), (d<0).sum(), (d==0).sum()))
# all consecutive 6-seed windows over seeds 0..39
above = 0; tot = 0; diffs = []
for i in range(35):
    m7 = t7[i:i+6].mean(); m5 = t5[i:i+6].mean(); diffs.append(m7-m5); tot += 1
    above += (m7 > 0.0267)
    if m7 > 0.0267:
        print("  window seeds %d-%d: meanTE@0.5=%.4f @0.7=%.4f (>0.0267)" % (i, i+5, m5, m7))
print("6-seed consecutive windows: %d/%d have meanTE@0.7 > 0.0267; mean window diff=%+.4f, sd=%.4f, max=%+.4f, min=%+.4f" %
      (above, tot, np.mean(diffs), np.std(diffs), max(diffs), min(diffs)))
print("windows where @0.7 mean > @0.5 mean: %d/%d" % (sum(1 for x in diffs if x > 0), tot))
print("seeds with TE@0.7 > 0.0267: %d/40 ; TE@0.5: %d/40 ; seed42 TE@0.5=%.4f @0.7=%.4f" %
      ((t7 > 0.0267).sum(), (t5 > 0.0267).sum(), t5[42] if 42 < 40 else float('nan'), float('nan')))