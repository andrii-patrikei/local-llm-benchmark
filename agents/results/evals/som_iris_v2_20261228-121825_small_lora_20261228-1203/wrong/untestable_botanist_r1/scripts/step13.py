import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("som_lab", som_lab)
W = som_lab.train_som(Xz, seed=42)
print("W", W)
print("W[0]", W[0])
print("X[0]", X[0])
print("y[0]", y[0])
def counts_wrong(node_species, W, y):
    wrong = (node_species != y)
    return (wrong.sum(), np.mean(wrong))
print("counts_wrong", counts_wrong)
print("counts_wrong(0,W,y)", counts_wrong(0, W, y))
def counts_correct(node_species, W, y):
    return ((node_species == y).sum(), np.mean(node_species))
print("counts_correct", counts_correct)
def counts_wrong_in_wrong_node(W, y):
    wrong = (np.argmin(som_lab.distances(Xz, W), axis=1) != y)
    return wrong.sum(), np.mean(wrong), np.mean(y[np.argmin(som_lab.distances(Xz, W), axis=1)])
print("counts_wrong_in_wrong_node", counts_wrong_in_wrong_node)
def counts_misclassified_by_seed(W, y, seed):
    return counts_wrong(np.argmin(som_lab.distances(Xz, W), axis=1), W, y)
def counts_misclassified_per_node(W, y):
    wrong = (np.argmin(som_lab.distances(Xz, W), axis=1) != y)
    return np.unique(wrong, return_counts=True)
seeds = list(range(200))
Ws = som_lab.train_many(Xz, seeds)
print("Ws shape", Ws.shape)
for name, res in [("counts_wrong", counts_wrong),
                  ("counts_correct", counts_correct),
                  ("counts_wrong_in_wrong_node", counts_wrong_in_wrong_node),
                  ("per_node_wrong_counts", counts_misclassified_per_node)]:
    print(name, "wrong", res[0], "mean_node", res[1] if len(res)>1 else "", "total", res[1]*len(res[0]) if len(res)>1 else 0)
for seed in seeds:
    print("seed", seed, "qe", som_lab.evaluate(Xz, Ws[seed], y, 8, 5)["qe"],
          "te", som_lab.evaluate(Xz, Ws[seed], y, 8, 5)["te"],
          "purity", som_lab.evaluate(Xz, Ws[seed], y, 8, 5)["purity"],
          "nodes_used", som_lab.evaluate(Xz, Ws[seed], y, 8, 5)["nodes_used"])
print("seed42", counts_misclassified_by_seed(Ws[42], y, 42))
print("seed42 node_species", np.unique(np.argmin(som_lab.distances(Xz, Ws[42]), axis=1), return_counts=True))
print("seed42 node_species != y", (np.argmin(som_lab.distances(Xz, Ws[42]), axis=1) != y).sum())
