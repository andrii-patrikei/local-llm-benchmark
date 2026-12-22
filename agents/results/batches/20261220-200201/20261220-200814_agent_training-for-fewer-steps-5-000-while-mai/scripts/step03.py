import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
P = {5000: [], 10000: []}; Q = {5000: [], 10000: []}; T = {5000: [], 10000: []}
for steps in (5000, 10000):
    for s in range(40):
        W, _ = som_lab.train_som(Xz, steps=steps, seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        P[steps].append(ev['purity']); Q[steps].append(ev['qe']); T[steps].append(ev['te'])
p5, p10 = np.array(P[5000]), np.array(P[10000])
q5, q10 = np.array(Q[5000]), np.array(Q[10000])
t5, t10 = np.array(T[5000]), np.array(T[10000])
print("seeds 0-39 purity mean 5k %.4f, 10k %.4f" % (p5.mean(), p10.mean()))
print("purity >0.95: 5k %d/40, 10k %d/40" % ((p5>0.95).sum(), (p10>0.95).sum()))
print("comparable purity (|diff|<=0.02): %d/40; <=0.03: %d/40" % ((np.abs(p5-p10)<=0.02).sum(), (np.abs(p5-p10)<=0.03).sum()))
print("QE: 5k worse on %d/40 seeds, mean diff +%.4f" % ((q5>q10).sum(), (q5-q10).mean()))
print("TE mean 5k %.4f vs 10k %.4f" % (t5.mean(), t10.mean()))
print("purity mean seeds 0-19 only: 5k %.4f" % p5[:20].mean())