import numpy as np, som_lab, os
X, Xz, y = som_lab.load_iris()
os.makedirs('tmp', exist_ok=True)
# constant schedule check
for t in [0, 500, 1999]:
    print(t, som_lab.schedule(t, 2000, (0.3,0.3), (0.5,0.5)))
for s in range(10):
    W, info = som_lab.train_som(Xz, seed=s)
    np.save(f'tmp/base_{s}.npy', W)
    m = som_lab.evaluate(Xz, W, y, 8, 5)
    print(s, round(m['qe'],4), round(m['te'],4), m['nodes_used'])