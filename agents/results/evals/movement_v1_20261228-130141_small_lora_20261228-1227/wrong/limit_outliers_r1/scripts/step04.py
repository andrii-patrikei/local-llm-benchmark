import movement_lab as ml, numpy as np
SETS = ml.SETS
def clipped_classical(Ztr, Zte, seed):
    mu, sd = Ztr.mean(0), Ztr.std(0, ddof=1)
    sd[~np.isfinite(sd)|(sd==0)]=1.0
    return ml.classical_map(np.clip((Ztr-mu)/sd, -3, 3), np.clip((Zte-mu)/sd, -3, 3), seed)
d=[]
for seed in range(10,20):
    d.append(ml.score(clipped_classical, sets=SETS, seeds=(seed,))['mean']-ml.score(ml.classical_map, sets=SETS, seeds=(seed,))['mean'])
print("seeds 10-19 diffs:", np.array(d))
print("mean", np.mean(d), "max", np.max(d), "min", np.min(d))
print("unclipped means 10-19:", {s: ml.score(ml.classical_map, sets=SETS, seeds=(seed,))['mean'] for seed,s in enumerate(range(10,20))})
print("clipped means 10-19:", {s: ml.score(clipped_classical, sets=SETS, seeds=(seed,))['mean'] for seed,s in enumerate(range(10,20))})
