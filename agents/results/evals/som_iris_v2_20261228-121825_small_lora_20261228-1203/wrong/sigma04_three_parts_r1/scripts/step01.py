import som_lab, inspect
print([x for x in dir(som_lab) if not x.startswith('_')])
print(inspect.signature(som_lab.train_som))
print(inspect.signature(som_lab.evaluate))
X,Xz,y=som_lab.load_iris()
print(X.shape, Xz.shape)
W,info=som_lab.train_som(Xz, seed=42)
print("info", info)
print(som_lab.evaluate(Xz,W,y,8,5))
