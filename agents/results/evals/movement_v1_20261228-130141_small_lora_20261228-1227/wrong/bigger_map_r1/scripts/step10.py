import os, movement_lab as ml, numpy as np
print("cwd", os.getcwd())
print("SETS", ml.SETS)
print("robust_links", ml.robust_links)
for seed in range(10):
    print("seed", seed)
    print("score5", ml.score(ml.robust_links, seeds=(seed,), sets=ml.SETS))
    print("score12", ml.score(ml.robust_links, seeds=(seed, size=12, passes=150), sets=ml.SETS))
