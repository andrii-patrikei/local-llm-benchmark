import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
X0, y0 = Xz[:100], y[:100]
X1, y1 = Xz[100:], y[100:]

# baseline: 10000 steps defaults
Ws = som_lab.train_many(Xz, range(10000))
print("Ws shape", Ws.shape)
ev = som_lab.evaluate_many(Xz, Ws, y, 8, 5)
print("baseline 0-9999", ev)
# train on 100 non-setosa, alpha 0.013 constant sigma 1.0, 2000 steps, init=W
Ws2 = som_lab.train_many(X0, range(200), alpha=(0.013, 0.013), sigma=(1.0, 1.0), init="data")
print("W2 shape", Ws2.shape)
ev2 = som_lab.evaluate_many(X0, Ws2, y0, 8, 5)
print("train_on_100", ev2)

# full 150 purity for own nodes
def own_purity(Xz, W):
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    correct = 0
    for node in np.unique(assign):
        _, counts = np.unique(y[assign==node], return_counts=True)
        correct += counts.max()
    return float(correct/len(y))
print("full purity own", own_purity(Xz, Ws), own_purity(X0, Ws2))

# paired comparison same seeds 0-199
Ws3 = som_lab.train_many(X1, range(200), alpha=(0.013, 0.013), sigma=(1.0, 1.0), init="data")
ev3 = som_lab.evaluate_many(X1, Ws3, y1, 16, 10)
print("16x10 paired", ev3)
