import inspect, som_lab as sl
print([x for x in dir(sl) if not x.startswith('_')])
print(inspect.getsource(sl.evaluate))
print(inspect.getsource(sl.train_som)[:2000])
X,Xz,y=sl.load_iris()
print(X.shape, Xz.shape, y.unique())
W,info=sl.train_som(Xz, seed=42)
print("base W", W.shape, "info keys", info.keys())
print(sl.evaluate(Xz,W,y,8,5))
