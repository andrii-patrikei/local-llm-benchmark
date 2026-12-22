import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
teb, tea = {}, {}
for s in range(1, 25):
    teb[s] = som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=s)[0], y, 8, 5)['te']
    tea[s] = som_lab.evaluate(Xz, som_lab.train_som(Xz, alpha=(0.7,0.01), seed=s)[0], y, 8, 5)['te']
seeds = sorted(teb)
bw = [np.mean([teb[s] for s in seeds[i:i+6]]) for i in range(19)]
aw = [np.mean([tea[s] for s in seeds[i:i+6]]) for i in range(19)]
print("19 windows: baseline mean range:", round(min(bw),4), "-", round(max(bw),4),
      "; 0.7 range:", round(min(aw),4), "-", round(max(aw),4))
print("windows with mean TE > 0.0267: baseline:", sum(x>0.0267 for x in bw), " 0.7:", sum(x>0.0267 for x in aw), "of 19")
print("windows where 0.7 > baseline:", sum(a>b for a,b in zip(aw,bw)), "of 19")
for i,(b_,a_) in enumerate(zip(bw,aw)):
    if a_>0.0267: print("window starting seed", seeds[i], ": base", round(b_,4), "0.7", round(a_,4))