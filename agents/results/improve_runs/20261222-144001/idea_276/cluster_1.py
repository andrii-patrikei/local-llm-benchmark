import numpy as np
from movement_lab import kmeans, vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, _ = kmeans(Ztr, 7, seed)
    gm = np.array([Ztr[lab == g].mean(0) for g in range(7)])
    bet = gm.var(0)
    wit = np.array([Ztr[lab == g].var(0) for g in range(7)]).mean(0)
    ratio = bet / (wit + 1e-9)
    w = np.ones(Ztr.shape[1])
    w[np.argsort(-ratio)[:10]] = 3.0
    return vote_links(Ztr * w, Zte * w, seed, maps=20, size=7, passes=200)