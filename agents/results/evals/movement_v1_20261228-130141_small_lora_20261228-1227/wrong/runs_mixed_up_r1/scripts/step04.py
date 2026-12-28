import movement_lab as ml, numpy as np, inspect
print('hits type', type(ml.hits(np.array([0,0,1]), np.array([0,0,1]), np.array([1,1,1]), np.array([1,1,1])))
X, y, child = ml.load('autocorr')
print('y counts', {v:int((y==v).sum()) for v in range(8)})
running = np.array([1,3,4])
def run_seeds(seed_list):
    res=[]
    for seed in seed_list:
        gtr, gte = ml.robust_links(X, X, seed)
        acc = ml.hits(gtr, gte, y, y)
        tot_err = int(np.sum(gte != gtr))
        names = ml.name_groups(gte, y)
        pred_run = names[running]
        true_run = y[running]
        mask = np.isin(true_run, running) & np.isin(pred_run, running) & (pred_run != true_run)
        prop = np.mean(mask) if tot_err else np.nan
        res.append({'seed':seed,'acc':float(acc.mean()),'tot_err':int(tot_err),'cond_err':int(np.sum(mask)),'prop':prop})
    return res
res=run_seeds(range(10))
for r in res: print(r)
print('mean prop', np.mean([r['prop'] for r in res]), 'sd', np.std([r['prop'] for r in res]))
print('frac seeds>0.5', np.mean([r['prop']>0.5 for r in res]), 'seeds>',[r['seed'] for r in res if r['prop']>0.5])
print('mean cond_err', np.mean([r['cond_err'] for r in res]), 'mean tot_err', np.mean([r['tot_err'] for r in res]))
print('score mean', np.mean([ml.score(ml.robust_links, seeds=[s], sets=('autocorr',))['autocorr'] for s in range(10)]))
