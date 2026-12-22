import numpy as np, som_lab, os
from som_lab import load_iris, train_som
os.makedirs("tmp", exist_ok=True)
X, Xz, y = load_iris()
alphas = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
seeds = list(range(10, 20))
for sigma in (0.5, 0.2):
    rms = []
    for a in alphas:
        for sd in seeds:
            Wf, _ = train_som(Xz, steps=10000, alpha=(a,a), sigma=(sigma,sigma), seed=sd)
            W8, _ = train_som(Xz, steps=8000, alpha=(a,a), sigma=(sigma,sigma), seed=sd)
            rms.append(float(np.sqrt(((Wf-W8)**2).mean())))
    np.save(f"tmp/sigma{sigma}_seeds1019.npz", np.array(rms).reshape(7,10))
    print(f"sigma={sigma} done, rms means:", np.round(np.array(rms).reshape(7,10).mean(axis=1), 5))