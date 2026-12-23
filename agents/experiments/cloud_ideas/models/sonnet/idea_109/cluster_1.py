import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, _ = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
    m = Ztr.mean(0)
    tot = ((Ztr - m) ** 2).sum(0)
    bet = sum((lab == g).sum() * (Ztr[lab == g].mean(0) - m) ** 2 for g in np.unique(lab))
    eta = bet / np.maximum(tot, 1e-12)
    w = eta / max(eta.max(), 1e-12)
    return vote_links(Ztr * w, Zte * w, seed, maps=20, size=7, passes=200)
