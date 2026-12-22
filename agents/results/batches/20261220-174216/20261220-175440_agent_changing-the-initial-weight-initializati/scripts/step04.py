import numpy as np
from som_lab import load_iris, train_som, node_species, evaluate

X, Xz, y = load_iris()
# seed 0: weights differ by up to 2.76 but all metrics identical -> check assignment relation
Wd, _ = train_som(Xz, seed=0, init="data")
Wn, _ = train_som(Xz, seed=0, init="normal", init_scale=0.05)
bd = node_species(Xz, Wd, y)
bn = node_species(Xz, Wn, y)
print("same BMU per sample:", np.array_equal(bd, bn))
# mirrored: node k at (r,c) <-> (r, cols-1-c) i.e. index r*cols + (cols-1-c)
rows, cols = 8, 5
mirr = np.array([ (k//cols)*cols + (cols-1 - k%cols) for k in range(rows*cols) ])
print("BMU_normal == mirror(BMU_data):", np.array_equal(bn, mirr[bd]))
# also try full 180 rotation
rot = np.array([ (rows-1 - k//cols)*cols + (cols-1 - k%cols) for k in range(rows*cols) ])
print("BMU_normal == rot180(BMU_data):", np.array_equal(bn, rot[bd]))
# how many samples have same BMU
print("fraction same BMU:", float((bd==bn).mean()))