import numpy as np
from itertools import permutations
from movement_lab import vote_links, kmeans

B = 6                      # bootstrap draws (runtime budget)
PERM = np.array(list(permutations(range(7))))
COLS = np.arange(7)


def _align(lab_ref, lab):
    """permutation pi that maximises agreement after remapping draw labels m = pi[lab]"""
    T = np.zeros((7, 7))
    np.add.at(T, (lab_ref, lab), 1)
    return PERM[int(T[PERM, COLS].sum(1).argmax())]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    rng = np.random.default_rng(seed)
    # children are unknown inside cluster(); approximate the 54 training children
    # by 54 k-means clusters of the rows and draw children with replacement
    pseudo, _ = kmeans(Ztr, 54, seed, starts=3)
    groups = np.unique(pseudo)
    Q = np.vstack([Ztr, Zte])
    atr = np.zeros((len(Ztr), 7))
    ate = np.zeros((len(Zte), 7))
    ref = None
    for b in range(B):
        pick = rng.integers(0, len(groups), 54)
        rows = np.concatenate([np.where(pseudo == g)[0] for g in groups[pick]])
        gq = vote_links(Ztr[rows], Q, seed + 1000 + b, maps=30, size=8, passes=100)[1]
        if ref is None:
            ref = gq
        else:
            gq = _align(ref, gq)[gq]
        oh = np.eye(7)[gq]
        atr += oh[:len(Ztr)]
        ate += oh[len(Ztr):]
    return atr.argmax(1), ate.argmax(1)