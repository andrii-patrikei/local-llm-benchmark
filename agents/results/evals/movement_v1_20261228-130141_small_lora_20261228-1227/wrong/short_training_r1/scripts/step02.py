import movement_lab as ml, numpy as np
SETS = ml.SETS; print("SETS", SETS)
diffs = []
for seed in range(10):
    r1 = ml.score(ml.robust_links, seeds=(seed,))
    r2 = ml.score(ml.robust_links, seeds=(seed, passes=100))
    d = r2['mean'] - r1['mean']  # passes100 - passes1000, negative = cost
    diffs.append(d)
    print(f"seed {seed}: passes1000 mean={r1['mean']:.4f} passes100 mean={r2['mean']:.4f} diff={d:.4f} per-set diff={np.array([r2[s]['mean']-r1[s]['mean'] for s in SETS]):.4f}")
print("n=", len(diffs), "mean diff (100-1000) =", np.mean(diffs), "sd diff =", np.std(diffs, ddof=1), "min", np.min(diffs), "max", np.max(diffs))
print("seeds where 100 worse (>0):", sum(1 for d in diffs if d>0), "of", len(diffs))
print("robust_map seeds 0-9 means:", [ml.score(ml.robust_map, seeds=(seed,))['mean'] for seed in range(10)])
