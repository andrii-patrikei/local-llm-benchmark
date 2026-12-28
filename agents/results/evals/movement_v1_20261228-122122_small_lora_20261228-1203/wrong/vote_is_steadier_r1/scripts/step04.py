import movement_lab as ml, numpy as np
print('sets', ml.SETS)
X, y, child = ml.load('rqa')
seeds = list(range(5))
for seed in seeds:
    r = ml.score(ml.robust_map, seeds=(seed,))
    v = ml.score(ml.vote_links, seeds=(seed,))
    d = v['mean'] - r['mean']
    print('seed', seed)
    print('robust', r['mean'], 'vote', v['mean'], 'diff', d)
    print('robust sd', r['mean'].std(ddof=1), 'vote sd', v['mean'].std(ddof=1))
    print('diff mean', d.mean(), 'diff sd', d.std(ddof=1), 'diff se', d.std(ddof=1)/np.sqrt(len(d)))
    print('diff min/max', d.min(), d.max())
    print('robust mean', r['mean'].mean(), 'vote mean', v['mean'].mean())
