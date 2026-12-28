import numpy as np, inspect
print(inspect.signature(__import__('som_lab').load_iris))
X, Xz, y = __import__('som_lab').load_iris()
print("shape", X.shape)
print("columns", X[:,0].name, X[:,1].name, X[:,2].name, X[:,3].name)
print("petal length", X[:,3].min(), X[:,3].max(), X[:,3].mean())
print("petal width", X[:,4].min(), X[:,4].max(), X[:,4].mean())
print("y", y[:5])
print("unique", np.unique(y))
