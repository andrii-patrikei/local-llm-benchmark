import movement_lab as ml, numpy as np
X, y, child = ml.load('rqa')
seeds = list(range(5, 10))
for seed in seeds:
    r = ml.score(ml.robust_map, seeds=(seed,))
    v = ml.score(ml.vote_links, seeds=(seed,))
    d = v['mean'] - r['mean']
    print('seed', seed, 'robust', r['mean'], 'vote', v['mean'], 'diff', d)
    print('robust mean', np.mean(r['mean']), 'vote mean', np.mean(v['mean']))
    print('diff mean', d.mean(), 'diff sd', d.std(ddof=1), 'diff se', d.std(ddof=1)/np.sqrt(len(d)))
    print('diff min/max', d.min(), d.max())
