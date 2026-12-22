import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

for rows, cols in [(7,3),(8,5)]:
    print(f"--- {rows}x{cols} ({rows*cols} nodes) ---")
    used, tes, qes = [], [], []
    for s in range(10):
        W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=s)
        ev = som_lab.evaluate(Xz, W, y, rows, cols)
        used.append(ev['nodes_used']); tes.append(ev['te']); qes.append(ev['qe'])
        print(f"seed {s}: used {ev['nodes_used']}/{rows*cols} util {ev['nodes_used']/(rows*cols):.4f}  QE {ev['qe']:.4f}  TE {ev['te']:.4f}  purity {ev['purity']:.4f}")
    print(f"mean used {np.mean(used):.2f}  util {np.mean(used)/(rows*cols):.4f}  mean TE {np.mean(tes):.4f}  mean QE {np.mean(qes):.4f}")

print("threshold for 7x3: 0.70*21 =", 0.70*21)
