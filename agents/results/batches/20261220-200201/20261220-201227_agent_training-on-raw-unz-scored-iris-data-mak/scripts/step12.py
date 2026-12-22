import som_lab, inspect, numpy as np
print(inspect.getsource(som_lab.train_som))
print(inspect.getsource(som_lab.initial_weights)[:600])
X, Xz, y = som_lab.load_iris()
for rep in range(3):
    W,info = som_lab.train_som(Xz, seed=42)
    ev=som_lab.evaluate(Xz,W,y,8,5)
    print(rep, "QE %.4f TE %.4f purity %.4f nodes %d"%(ev['qe'],ev['te'],ev['purity'],ev['nodes_used']))