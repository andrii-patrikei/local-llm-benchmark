import som_lab, numpy as np
X,Xz,y=som_lab.load_iris()
seeds=list(range(200,300))
e05=som_lab.evaluate_many(Xz,som_lab.train_many(Xz,seeds,sigma=(3.0,0.5)),y,8,5)
e04=som_lab.evaluate_many(Xz,som_lab.train_many(Xz,seeds,sigma=(3.0,0.4)),y,8,5)
for k in ['qe','te','nodes_used']:
    print(k, '0.5 mean', e05[k].mean(), '0.4 mean', e04[k].mean(), 'diff', (e04[k]-e05[k]).mean(), 'se', (e04[k]-e05[k]).std(ddof=1)/np.sqrt(len(seeds)), 'frac04_lower', (e04[k]<e05[k]).mean())
