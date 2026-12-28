import movement_lab as ml, numpy as np
print("baseline robust_map seeds (1):", ml.score(ml.robust_map, seeds=(1,)))
# also robust_links default 1000 for comparison
print("baseline robust_links seeds (1):", ml.score(ml.robust_links, seeds=(1,)))
