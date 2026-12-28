import movement_lab as ml, numpy as np
X, y, child = ml.load('autocorr')
running = np.array([1,3,4])
seed=2
gtr, gte = ml.robust_links(X, X, seed)
print('equal', np.array_equal(gtr, gte), 'tot_err', int(np.sum(gte!=gtr)))
names = ml.name_groups(gte, y)
print('names shape', names.shape, 'unique', np.unique(names))
print('y[2:10]', y[2:10], 'gtr[2:10]', gtr[2:10], 'gte[2:10]', gte[2:10])
for i in range(432):
    if gte[i]!=gtr[i]:
        print('mis', i, 'gtr', gtr[i], 'gte', gte[i], 'names', names[i] if i<len(names) else 'NA')
print('cond loop check first 5 mis')
for i in range(5):
    yi=y[i]; pn=names[yi] if yi<len(names) else None
    print(i, yi, pn, yi in running, pn in running, pn!=yi if pn is not None else None)
