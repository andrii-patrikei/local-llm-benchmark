import movement_lab as ml, numpy as np
X, y, child = ml.load('autocorr')
running = np.array([1,3,4])
def run_seeds(seed_list):
    res=[]
    for seed in seed_list:
        gtr, gte = ml.robust_links(X, X, seed)
        acc = ml.hits(gtr, gte, y, y)
        tot_err = int(np.sum(gte != gtr))
        names = ml.name_groups(gte, y)
        pred_name = np.full(len(y), -1, dtype=int)
        for i in np.unique(y):
            if i < len(names): pred_name[np.isin(y, (i,))] = names[i]
        # Actually simpler: names[y] only for valid
        cond = np.zeros(len(y), dtype=bool)
        for i in range(len(y)):
            yi = y[i]
            if yi in running and names[yi] in running and names[yi] != yi:
                cond[i]=True
        prop = np.mean(cond) if tot_err else np.nan
        res.append({'seed':seed,'acc':float(acc.mean()),'tot_err':int(tot_err),'cond_err':int(np.sum(cond)),'prop':prop})
    return res
res=run_seeds(range(10))
for r in res: print(r)
print('mean prop', np.mean([r['prop'] for r in res]), 'sd', np.std([r['prop'] for r in res]))
print('frac seeds>0.5', np.mean([r['prop']>0.5 for r in res]), 'seeds>',[r['seed'] for r in res if r['prop']>0.5])
print('mean cond_err', np.mean([r['cond_err'] for r in res]), 'mean tot_err', np.mean([r['tot_err'] for r in res]))
print('score mean', np.mean([ml.score(ml.robust_links, seeds=[s], sets=('autocorr',))['autocorr'] for s in range(10)]))
