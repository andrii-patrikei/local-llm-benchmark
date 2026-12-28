import movement_lab as ml, numpy as np
SETS = ml.SETS
diffs = []
for seed in range(10):
    r1 = ml.score(ml.robust_links, seeds=(seed,))
    r2 = ml.score(ml.robust_links, seeds=(seed,), passes=100)  # wait this still...
    print("seed", seed)
    # Actually robust_links signature has passes, score does not - call via robust_links
    # Re-run loop correctly
    r1 = ml.score(ml.robust_links, seeds=(seed,))
    r2 = ml.score(ml.robust_links, seeds=(seed,), passes=100)
    print("r1", r1, "r2", r2)
