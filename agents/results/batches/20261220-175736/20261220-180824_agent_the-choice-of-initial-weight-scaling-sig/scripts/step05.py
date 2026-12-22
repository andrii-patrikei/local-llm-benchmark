from som_lab import load_iris, train_som, distances, quantisation_error, topographic_error, evaluate
import numpy as np

X, Xz, y = load_iris()
Wd,_ = train_som(Xz, seed=0, init="data")
Wn,_ = train_som(Xz, seed=0, init="normal")
d2d, d2n = distances(Xz,Wd), distances(Xz,Wn)
ad, an = np.argmin(d2d,axis=1), np.argmin(d2n,axis=1)
diff = np.where(ad!=an)[0]
print("n samples with different assignment:", len(diff), diff[:10])
print("QE data:", quantisation_error(d2d), "QE normal:", quantisation_error(d2n))
print("TE data:", topographic_error(d2d,5), "TE normal:", topographic_error(d2n,5))
print("evaluate data:", evaluate(Xz,Wd,y,8,5))
print("evaluate normal:", evaluate(Xz,Wn,y,8,5))
# check ties: for samples where assignment differs, is min distance tied?
for i in diff[:5]:
    s = np.sort(d2d[i]); print(f"sample {i}: two smallest d2 data {s[0]:.6f} {s[1]:.6f}; normal {np.sort(d2n[i])[0]:.6f}")