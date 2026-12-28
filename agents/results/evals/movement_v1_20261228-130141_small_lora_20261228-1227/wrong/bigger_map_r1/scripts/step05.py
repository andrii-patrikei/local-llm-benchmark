import os
os.environ['SOM_THREADS']='1'
import movement_lab as ml, numpy as np
print("n seeds", 10)
means5 = {}
means12 = {}
for seed in range(10):
    means5[seed] = ml.score(ml.robust_links, seeds=(seed,), sets=ml.SETS)["mean"]
    means12[seed] = ml.score(ml.robust_links, seeds=(seed, size=12, passes=150), sets=ml.SETS)["mean"]
for seed in range(10):
    print(seed, "5-set mean 5x5:", round(means5[seed],5), "12x12:", round(means12[seed],5), "diff:", round(means12[seed]-means5[seed],5))
diffs = np.array([means12[s]-means5[s] for s in range(10)])
print("paired diffs:", diffs)
print("counts 12>5:", np.sum(diffs>0), "12==5:", np.sum(diffs==0), "12<5:", np.sum(diffs<0))
print("mean diff", round(np.mean(diffs),5), "se", round(np.std(diffs, ddof=1)/np.sqrt(len(diffs)),5), "std", round(np.std(diffs, ddof=1),5))
print("min diff", diffs.min(), "max diff", diffs.max())
