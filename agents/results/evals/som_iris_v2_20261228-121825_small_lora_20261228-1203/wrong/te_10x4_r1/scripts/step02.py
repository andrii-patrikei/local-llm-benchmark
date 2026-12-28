import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
seeds = np.arange(200)  # 0..199
Ws8 = som_lab.train_many(Xz, seeds, rows=8, cols=5)
Ws10 = som_lab.train_many(Xz, seeds, rows=10, cols=4)
e8 = som_lab.evaluate_many(Xz, Ws8, y, 8, 5)
e10 = som_lab.evaluate_many(Xz, Ws10, y, 10, 4)
for k in ['qe','te','nodes_used','purity']:
    print(k, '8x5 mean', float(np.mean(e8[k])), '10x4 mean', float(np.mean(e10[k])))
d = e10['te'] - e8['te']  # 10x4 minus 8x5
print('TE diff mean', float(np.mean(d)), 'se', float(np.std(d, ddof=1)/np.sqrt(len(d))), 'median', float(np.median(d)))
print('TE diff count 10x4 lower', int(np.sum(d<0)), '/200'), 'count diff 0', int(np.sum(d==0)))
print('qe diff mean', float(np.mean(e10['qe']-e8['qe'])), 'te diff count higher 10x4', int(np.sum(d>0)))
print('nodes_used diff mean', float(np.mean(e10['nodes_used']-e8['nodes_used'])))
print('first10 diff', d[:10])
