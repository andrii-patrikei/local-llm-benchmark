import os, movement_lab as ml, numpy as np
os.environ['SOM_THREADS']='1'
means5 = {}
means12 = {}
for seed in range(10):
    means5[seed] = ml.score(ml.robust_links, seeds=(seed,), sets=ml.SETS)["mean"]
    means12[seed] = ml.score(ml.robust_links, seeds=(seed, size=12, passes=150), sets=ml.SETS)["mean"]
for seed in range(10):
    print(seed, "5x5", round(means5[seed],5), "12x12", round(means12[seed],5), "diff", round(means12[seed]-means5[seed],5))
d=np.array([means12[s]-means5[s] for s in range(10)])
print("diffs", d, "counts", np.sum(d>0), np.sum(d==0), np.sum(d<0))
print("mean", round(np.mean(d),5), "se", round(np.std(d,ddof=1)/np.sqrt(10),5), "std", round(np.std(d,ddof=1),5))
print("min", d.min(), "max", d.max())
