import som_lab, numpy as np
X,Xz,y=som_lab.load_iris()
seeds=list(range(300))
Ws05=som_lab.train_many(Xz, seeds, sigma=(3.0,0.5))
Ws04=som_lab.train_many(Xz, seeds, sigma=(3.0,0.4))
e05=som_lab.evaluate_many(Xz, Ws05, y, 8, 5)
e04=som_lab.evaluate_many(Xz, Ws04, y, 8, 5)
for k in ['qe','te','nodes_used','purity']:
    print(k, '0.5 mean', e05[k].mean(), '0.4 mean', e04[k].mean(), 'diff04-05', (e04[k]-e05[k]).mean(), 'se', (e04[k]-e05[k]).std(ddof=1)/np.sqrt(len(seeds)), 'frac04_lower', (e04[k]<e05[k]).mean(), 'frac04_higher', (e04[k]>e05[k]).mean())
print('qe diff mean', (e04['qe']-e05['qe']).mean(), 'te diff mean', (e04['te']-e05['te']).mean(), 'nodes diff mean', (e04['nodes_used']-e05['nodes_used']).mean())
# also per seed for some checks
for k in e04:
    print(k, 'std', e04[k].std(ddof=1))
print('qe 0.5 median', np.median(e05['qe']), '0.4 median', np.median(e04['qe']))
