import movement_lab as ml, numpy as np
X, y, child = ml.load('autocorr')
running = np.array([1,3,4])
def check(seed):
    gtr, gte = ml.robust_links(X, X, seed)
    tot = int(np.sum(gte != gtr))
    if tot == 0:
        return {'seed':seed,'tot_err':0,'cond_err':0,'prop':np.nan,'gtr_equal':np.array_equal(gtr,gte)}
    names = ml.name_groups(gte, y)
    cond = np.zeros(len(y))
    for i in range(len(y)):
        if gte[i]!=gtr[i]:
            cond[i] = np.isin(y[i], running) and np.isin(names[y[i]], running) and names[y[i]] != y[i]
    return {'seed':seed,'tot_err':tot,'cond_err':int(np.sum(cond)),'prop':np.mean(cond)}
for s in range(20):
    print(check(s))
