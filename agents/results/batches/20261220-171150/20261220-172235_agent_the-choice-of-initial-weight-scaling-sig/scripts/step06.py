import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
qe_d, qe_n = [], []
for s in range(1, 11):
    W, _ = som_lab.train_som(Xz, seed=s, init="data")
    W2, _ = som_lab.train_som(Xz, seed=s, init="normal")
    qe_d.append(som_lab.evaluate(Xz, W, y, 8, 5)['qe'])
    qe_n.append(som_lab.evaluate(Xz, W2, y, 8, 5)['qe'])
qe_d = np.array(qe_d); qe_n = np.array(qe_n)
print("QE data :", np.round(qe_d, 4).tolist(), "mean %.5f" % qe_d.mean())
print("QE normal:", np.round(qe_n, 4).tolist(), "mean %.5f" % qe_n.mean())
print("QE diff mean %.5f, max |diff| %.5f" % ((qe_n - qe_d).mean(), np.abs(qe_n - qe_d).max()))
# sensitivity: larger init scale
nu = []
for s in range(1, 11):
    W, _ = som_lab.train_som(Xz, seed=s, init="normal", init_scale=1.0)
    nu.append(som_lab.evaluate(Xz, W, y, 8, 5)['nodes_used'])
print("init_scale=1.0 nodes_used:", nu, "mean %.2f" % np.mean(nu))