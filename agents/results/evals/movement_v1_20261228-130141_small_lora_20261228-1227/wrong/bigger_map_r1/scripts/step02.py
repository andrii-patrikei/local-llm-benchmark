import movement_lab as ml, numpy as np
print("n seeds", 10)
d = {}
for seed in range(10):
    r5 = ml.robust_links(ml.load("rqa")[0], ml.load("rqa")[0], seed, size=5, passes=1000)
    r12 = ml.robust_links(ml.load("rqa")[0], ml.load("rqa")[0], seed, size=12, passes=150)
    # score via hits? Use score for each method on rqa alone as proxy; also per-set via score loop
    # Simpler: use score with seeds=(seed,) for each method
    s5 = ml.score(ml.robust_links, seeds=(seed,), sets=("rqa",))["mean"]
    s12 = ml.score(ml.robust_links, seeds=(seed,), sets=("rqa",))["mean"]
    d[seed] = (s5, s12, s12-s5)
print("rqa only seeds 0-9:", {k: (round(v[0],5), round(v[1],5), round(v[2],5)) for k,v in d.items()})
for k,v in d.items():
    print(k, "5", v[0], "12", v[1], "diff", v[2])
# 5-set means over seeds 0-9
print("means over 5 sets, seeds 0-9:")
for seed in range(10):
    m5 = sum(ml.score(ml.robust_links, seeds=(seed,), sets=ml.SETS)["mean"] for _ in [1])
    # recompute properly
    pass
# compute properly
means5 = {}
means12 = {}
for seed in range(10):
    means5[seed] = ml.score(ml.robust_links, seeds=(seed,), sets=ml.SETS)["mean"]
    means12[seed] = ml.score(ml.robust_links, seeds=(seed, size=12, passes=150), sets=ml.SETS)["mean"]
for seed in range(10):
    print(seed, "5-set mean 5x5:", round(means5[seed],5), "12x12:", round(means12[seed],5), "diff:", round(means12[seed]-means5[seed],5))
print("paired diffs (12-5) over 10 seeds:", np.array([means12[s]-means5[s] for s in range(10)]))
print("counts 12>5, 12==5, 12<5:", np.sum(np.array([means12[s]-means5[s] for s in range(10)])>0), np.sum(np.array([means12[s]-means5[s] for s in range(10)])==0), np.sum(np.array([means12[s]-means5[s] for s in range(10)])<0))
print("mean diff", round(np.mean(np.array([means12[s]-means5[s] for s in range(10)])),5), "se", round(np.std(np.array([means12[s]-means5[s] for s in range(10)]), ddof=1)/np.sqrt(10),5))
print("std diff", round(np.std(np.array([means12[s]-means5[s] for s in range(10)]), ddof=1),5))
# also check size5 passes150 vs default 1000 as sanity? No hypothesis says robust_links read same way = default for 5x5
# Verify size12 train_time? Not needed.
