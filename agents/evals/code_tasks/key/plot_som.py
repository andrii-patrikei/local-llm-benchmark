import csv

import matplotlib.pyplot as plt
import numpy as np

with open("weights.csv") as f:
    W = np.array([[float(r[f"w{j}"]) for j in (1, 2, 3, 4)] for r in csv.DictReader(f)]).reshape(8, 5, 4)
with open("nodes.csv") as f:
    node = np.array([int(r["node"]) for r in csv.DictReader(f)])
with open("iris.csv") as f:
    species = np.array([r["Species"] for r in csv.DictReader(f)])
U = np.zeros((8, 5))
for r in range(8):
    for c in range(5):
        near = [(r + a, c + b) for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + a < 8 and 0 <= c + b < 5]
        U[r, c] = np.mean([np.linalg.norm(W[r, c] - W[q]) for q in near])
fig, ax = plt.subplots(1, 3, figsize=(11, 5.6), dpi=100, layout="constrained")
for a, values, title in ((ax[0], U, "U-matrix: distance to the neighbours"), (ax[2], W[:, :, 2], "Petal length (z-scored)")):
    fig.colorbar(a.imshow(values, origin="lower", cmap="viridis"), ax=a, shrink=0.8)
    a.set_title(title)
place = {}
for name, color, marker in (("setosa", "#2a6fbb", "o"), ("versicolor", "#e07b39", "s"), ("virginica", "#4b9c5f", "^")):
    P = []
    for i in np.flatnonzero(species == name):
        k = node[i]
        n = place[k] = place.get(k, -1) + 1
        P.append((k % 5 - 0.36 + 0.18 * (n % 5), k // 5 - 0.36 + 0.18 * (n // 5)))
    ax[1].scatter(*np.array(P).T, s=16, c=color, marker=marker, label=name)
ax[1].set(xlim=(-0.5, 4.5), ylim=(-0.5, 7.5), aspect="equal", title="150 flowers")
for a in ax:
    a.set(xlabel="column", ylabel="row", xticks=range(5), yticks=range(8))
fig.legend(loc="outside lower center", ncols=3)
fig.savefig("map.png")
