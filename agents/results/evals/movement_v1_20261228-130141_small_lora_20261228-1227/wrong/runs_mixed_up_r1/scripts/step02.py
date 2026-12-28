import movement_lab as ml, numpy as np, inspect
X, y, child = ml.load('autocorr')
print('y counts', {v: int((y==v).sum()) for v in range(8)})
running = np.array([1,3,4])
def run_seeds(seed_list):
    results = []
    for seed in seed_list:
        Ztr, Zte = X, X  # autocorr not standardized internally? score standardizes
        gtr, gte = ml.robust_links(Ztr, Zte, seed)
        acc = ml.hits(gtr, gte, y, y)
        tot_err = int(np.sum(gte != gtr))
        # predicted group name
        names = ml.name_groups(gte, y)
        pred_run = names[running]
        true_run = y[running]
        # condition: true running, predicted running, predicted != true
        mask = true_run.in_(running) & pred_run.in_(running) & (pred_run != true_run)
        cond_err = int(np.sum(mask))
        prop = cond_err / tot_err if tot_err else np.nan
        results.append({'seed': seed, 'acc': acc, 'tot_err': tot_err, 'cond_err': cond_err, 'prop': prop,
                        'true_run_err': int(np.sum(true_run != pred_run & running)),
                        'non_run_pred': int(np.sum(~running[y] & pred_run == running))})
    return results
res = run_seeds(range(10))
for r in res:
    print(r)
print('mean prop', np.mean([r['prop'] for r in res]), 'sd', np.std([r['prop'] for r in res]))
print('fraction seeds >0.5', np.mean([r['prop']>0.5 for r in res]), 'seeds:', [r['seed'] for r in res if r['prop']>0.5])
print('mean cond_err', np.mean([r['cond_err'] for r in res]), 'mean tot_err', np.mean([r['tot_err'] for r in res]))
# also overall accuracy mean via score for sanity
print('score autocorr mean 10 seeds', np.mean([ml.score(ml.robust_links, seeds=[seed], sets=('autocorr',))[0] for seed in range(10)]))
