import numpy as np, som_lab
exec(open("scripts/step07.py").read().split("run_check(6000")[0])
species = ["setosa","versicolor","virginica"]
sp = "setosa"
a_fix, s_fix = som_lab.schedule(5999, 10000, (0.5,0.01), (3.0,0.5))
Wpre = my_train(6000, 0)
assign = np.argmin(som_lab.distances(Xz, Wpre), axis=1)
maj = {}
for node in np.unique(assign):
    _, counts = np.unique(y[assign==node], return_counts=True)
    vals = np.unique(y[assign==node])
    maj[node] = species[int(np.argmax(counts))]
nodes = [k for k,s in maj.items() if s==sp]
print("pre setosa-owned nodes:", nodes)
Wp = my_train(6000, 0, lesion=sp, lesion_steps=2000, a_fix=a_fix, s_fix=s_fix)
pa = np.argmin(som_lab.distances(Xz, Wp), axis=1)
pmaj = {}
for node in np.unique(pa):
    _, counts = np.unique(y[pa==node], return_counts=True)
    pmaj[node] = species[int(np.argmax(counts))]
for k in nodes:
    sel = y[pa==k]
    print(f"node {k}: post maj={pmaj.get(k)}, counts={dict(zip(*np.unique(sel, return_counts=True)))}")
kept1 = sum(1 for k in nodes if pmaj.get(k)==sp)
kept3 = sum(1 for k in nodes if (pa==k).any() and np.any(y[pa==k]==sp))
print("V1 kept:", kept1, "/", len(nodes), " V3 kept:", kept3)