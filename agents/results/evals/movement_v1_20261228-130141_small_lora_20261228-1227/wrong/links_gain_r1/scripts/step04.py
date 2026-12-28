import movement_lab as ml, numpy as np
def run(seed):
    return ml.score(ml.robust_map, seeds=(seed,), sets=ml.SETS), ml.score(ml.robust_links, seeds=(seed,), sets=ml.SETS)
diffs=[]
for seed in range(10,20):
    rm,rl=run(seed)
    diffs.append(rl['mean']-rm['mean'])
    print(f"seed {seed}: rm={rm['mean']:.5f} rl={rl['mean']:.5f} diff={diffs[-1]:.5f}")
print(f"mean diff={np.mean(diffs):.5f} sd={np.std(diffs,ddof=1):.5f} max={np.max(diffs):.5f}")
