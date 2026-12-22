import som_lab, numpy as np, inspect
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print({k: (round(v,4) if isinstance(v,float) else v) for k,v in ev.items()})
print(inspect.signature(som_lab.train_som))
# PCA of Xz for the projection plane
mu = Xz.mean(0)
U,S,Vt = np.linalg.svd(Xz - mu, full_matrices=False)
print("PC1 var frac", round(S[0]**2/(S**2).sum(),3), "PC2", round(S[1]**2/(S**2).sum(),3))
# hand example of plaquette signed area
p = np.array([[0,0],[1,0],[1,1],[0,1]],float)  # CCW unit square
a,b,c,d = p
area = 0.5*((a[0]*b[1]-b[0]*a[1])+(b[0]*c[1]-c[0]*b[1])+(c[0]*d[1]-d[0]*c[1])+(d[0]*a[1]-a[0]*d[1]))
print("CCW square area", area)