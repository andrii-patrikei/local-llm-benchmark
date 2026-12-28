import movement_lab as ml, numpy as np
SETS = ml.SETS
def run(seed):
    # both methods use train_map robust defaults, size 5, passes 1000
    rm = ml.score(ml.robust_map, seeds=(seed,), sets=SETS)
    rl = ml.score(ml.robust_links, seeds=(seed,), sets=SETS)
    return rm, rl

diffs = []
for seed in range(10):
    rm, rl = run(seed)
    diffs.append(rl['mean']-rm['mean'])
    print(f"seed {seed}: rm mean={rm['mean']:.5f} rl mean={rl['mean']:.5f} diff={diffs[-1]:.5f}")
print(f"n={len(diffs)} robust_links>robust_map: {sum(1 for d in diffs if d>0)}/{len(diffs)}")
print(f"mean diff={np.mean(diffs):.5f} sd diff={np.std(diffs, ddof=1):.5f} min={np.min(diffs):.5f} max={np.max(diffs):.5f}")
print(f"mean diff >2.0 ? {np.mean(diffs)>2.0}  mean-rm>rl: {np.mean(diffs)>2.0}")
print("per-set means rm/rl:", {k:(rm[k], rl[k]) for k in SETS})
