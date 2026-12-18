import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

te = [som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=s)[0], y, rows, cols)["te"] for s in range(20)]
print("TE mean:", round(float(np.mean(te)), 4), " min:", round(min(te), 4), " max:", round(max(te), 4))
