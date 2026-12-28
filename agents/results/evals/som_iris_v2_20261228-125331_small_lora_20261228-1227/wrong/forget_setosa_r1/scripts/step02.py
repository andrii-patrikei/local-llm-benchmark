import numpy as np
from som_lab import load_iris, train_som, evaluate, evaluate_many, node_species, distances, train_many
X, Xz, y = load_iris()
print("baseline seed42", evaluate(Xz, train_som(Xz, seed=42)[0], y, 8, 5))
Ws = train_many(Xz, list(range(200)))
print("Ws", Ws.shape)
mask = y != 'setosa'
for W in Ws:
    bmus = node_species(Xz, W, y)
    s_bmu = set(bmus[y=='setosa'])
    n_bmu = set(bmus[mask])
    print(np.sum(s_bmu - n_bmu), s_bmu, n_bmu)
    if np.sum(s_bmu - n_bmu) == 0:
        print("  ALL NON-SETOSA ALSO OWN SOME SETOSA NODE")
        break
