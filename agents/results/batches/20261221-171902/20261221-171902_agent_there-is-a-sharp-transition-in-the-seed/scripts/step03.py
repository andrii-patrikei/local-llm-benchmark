import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
step_counts = [500,1000,2000,4000,6000,8000,10000,15000,20000]
seeds = list(range(12,24))
ratios = {}
for sc in step_counts:
    qes = []
    for s in seeds:
        W, info = som_lab.train_som(Xz, steps=sc, seed=s)
        qes.append(som_lab.evaluate(Xz, W, y, 8, 5)['qe'])
    qes = np.array(qes); ratios[sc] = (qes.max()-qes.min())/qes.mean()
    print(sc, "QE mean %.4f ratio %.4f" % (qes.mean(), ratios[sc]))
print("drop 2000->6000: %.4f (relative %.1f%%)" % (ratios[2000]-ratios[6000], 100*(ratios[2000]-ratios[6000])/ratios[2000]))
print("ratios >=10000:", [round(ratios[s],4) for s in (10000,15000,20000)])
best = max(zip(step_counts[:-1], step_counts[1:], [ratios[a]-ratios[b] for a,b in zip(step_counts[:-1],step_counts[1:])]), key=lambda t:t[2])
print("steepest drop: %d->%d, %.4f" % best)