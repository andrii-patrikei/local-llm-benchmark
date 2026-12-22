import inspect, som_lab, numpy as np
print(inspect.getsource(som_lab.train_som))
X, Xz, y = som_lab.load_iris()
for sc in [0.05, 2.0]:
    W0 = som_lab.initial_weights(Xz, 8, 5, "normal", 42, init_scale=sc)
    print("initial_weights scale", sc, "std=%.4f"%W0.std(), W0[0])