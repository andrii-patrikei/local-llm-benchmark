import som_lab, numpy as np, math

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def inside_hull_4d(p, S, iters=20000):
    """Min ||S^T lam - p||^2 s.t. lam>=0, sum lam=1 by projected gradient; inside if ~0."""
    n = S.shape[0]
    lam = np.full(n, 1.0/n)
    L = np.linalg.norm(S, axis=1).max()**2
    step = 1.0/L
    for _ in range(iters):
        g = -2.0 * S @ (S.T @ lam - p)
        lam = lam - step*g
        lam = np.maximum(lam, 0.0); lam /= lam.sum()
    return float(np.linalg.norm(S.T @ lam - p))

tot_un=0; tot_out=0; tot_b=0; per_seed=[]
for s in list(range(15))+[42]:
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=s)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    used = np.unique(assign); unused = np.setdiff1d(np.arange(40), used)
    r = unused//cols; c = unused%cols
    bnd = ((r==0)|(r==rows-1)|(c==0)|(c==cols-1))
    Su = W[used]
    outs = [inside_hull_4d(W[k], Su) > 1e-3 for k in unused]
    tot_un += len(unused); tot_out += int(sum(outs)); tot_b += int(bnd.sum())
    per_seed.append((s, len(unused), int(bnd.sum()), bnd.mean(), sum(outs)))
    if s==42:
        print("seed42 unused pos:", [(int(a),int(b_)) for a,b_ in zip(r,c)], "bnd=%d"%bnd.sum(), "outside=%d"%sum(outs))
print("per seed (seed, n_un, n_bnd, frac, n_outside4D):")
for t in per_seed: print(t)
print("pooled: boundary %d/%d = %.3f ; outside 4D hull %d/%d"%(tot_b, tot_un, tot_b/tot_un, tot_out, tot_un))
# binomial one-sided test: observed boundary count vs chance 0.65
p0 = 26/40
pv = sum(math.comb(tot_un,k)*p0**k*(1-p0)**(tot_un-k) for k in range(0, tot_b+1))
print("one-sided binomial p (fewer boundary than chance): %.2e"%pv)
print("chance fraction =", p0)
