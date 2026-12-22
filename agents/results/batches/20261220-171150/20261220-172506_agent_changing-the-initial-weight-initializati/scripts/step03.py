import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()

for seed in [0, 42]:
    Wd, idd = som_lab.train_som(Xz, init="data", seed=seed)
    Wn, inn = som_lab.train_som(Xz, init="normal", seed=seed)
    print(f"seed {seed}: W0 equal? {np.array_equal(idd['W0'], inn['W0'])}")
    print(f"   W0 norm data={np.abs(idd['W0']).max():.3f}  normal={np.abs(inn['W0']).max():.3f}")
    print(f"   sample_idx equal? {np.array_equal(idd['sample_idx'], inn['sample_idx'])}")
    print(f"   final W equal? {np.array_equal(Wd, Wn)}  max|dW|={np.abs(Wd-Wn).max():.6f}")
    evd = som_lab.evaluate(Xz, Wd, y, 8, 5)
    evn = som_lab.evaluate(Xz, Wn, y, 8, 5)
    print(f"   TE data={evd['te']:.4f} normal={evn['te']:.4f}")