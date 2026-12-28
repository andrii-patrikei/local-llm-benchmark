import som_lab, inspect
print(inspect.getsource(som_lab.evaluate))
print(inspect.getsource(som_lab.evaluate_many))
X,Xz,y=som_lab.load_iris()
print(X.shape, Xz.shape, y[:5])
W,info=som_lab.train_som(Xz, seed=42)
print("W",W.shape, info)
print("qe",som_lab.quantisation_error(Xz,W), "te",som_lab.topographic_error(Xz,W), "purity",som_lab.purity(Xz,W,y))
print("schedule",som_lab.schedule(0,10000,(0.5,0.01),(3.0,0.5)))
