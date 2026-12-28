import som_lab, inspect
print(inspect.getsource(som_lab.evaluate))
print(inspect.getsource(som_lab.evaluate_many))
X,Xz,y=som_lab.load_iris()
print(X.shape, Xz.shape, y[:5])
W,info=som_lab.train_som(Xz, seed=42)
print("W",W.shape, info["qe_trace"][:3])
print(som_lab.evaluate(Xz,W,y,8,5))
