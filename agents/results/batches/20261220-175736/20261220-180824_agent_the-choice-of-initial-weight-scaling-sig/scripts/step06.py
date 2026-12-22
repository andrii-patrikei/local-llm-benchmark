from som_lab import load_iris, train_som
import numpy as np

X, Xz, y = load_iris()
for sd in [0,1,2,3,4]:
    Wd,_ = train_som(Xz, seed=sd, init="data")
    Wn,_ = train_som(Xz, seed=sd, init="normal")
    A, B = Wd.reshape(8,5,4), Wn.reshape(8,5,4)
    print(sd, "fliplr:", np.allclose(A, B[:, ::-1], atol=1e-8),
          "flipud:", np.allclose(A, B[::-1, :], atol=1e-8),
          "identical:", np.allclose(A, B, atol=1e-8))