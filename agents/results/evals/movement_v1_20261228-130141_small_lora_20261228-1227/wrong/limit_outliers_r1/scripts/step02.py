import movement_lab as ml, numpy as np
SETS = ml.SETS
def clipped_classical(Ztr, Zte, seed):
    mu, sd = Ztr.mean(0), Ztr.std(0, ddof=1)
    sd[~np.isfinite(sd)|(sd==0)]=1.0
    Ztr_c = np.clip((Ztr-mu)/sd, -3, 3)
    Zte_c = np.clip((Zte-mu)/sd, -3, 3)
    return ml.classical_map(Ztr_c, Zte_c, seed)
results={}
d={}
for seed in range(10):
    r=ml.score(clipped_classical, sets=SETS, seeds=(seed,))
    results[seed]=r
    d[seed]=r['mean']-ml.score(ml.classical_map, sets=SETS, seeds=(seed,))['mean']
    print(f"seed {seed} clipped mean={r['mean']:.4f} unclipped={ml.score(ml.classical_map, sets=SETS, seeds=(seed,))['mean']:.4f} diff={d[seed]:.4f}")
print("diffs:", d)
print("mean diff", np.mean(d), "sd diff", np.std(d, ddof=1), "frac >=3", np.mean([x>=3 for x in d]), "count >=3", np.sum([x>=3 for x in d]), "frac >=0", np.mean([x>=0 for x in d]))
print("unclipped means per set:", {s: ml.score(ml.classical_map, sets=SETS, seeds=range(10))['mean'] for s in SETS})
print("clipped means per set:", {s: results[s]['mean'] for s in SETS})
