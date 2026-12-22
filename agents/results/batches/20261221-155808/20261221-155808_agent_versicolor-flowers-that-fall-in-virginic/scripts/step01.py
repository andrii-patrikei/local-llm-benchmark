import som_lab, inspect, numpy as np
X,Xz,y = som_lab.load_iris()
print("shapes", X.shape, Xz.shape, np.unique(y, return_counts=True))
print(inspect.getsource(som_lab.evaluate))
print(inspect.getsource(som_lab.node_species))
print(inspect.getsource(som_lab.purity))