import numpy as np
from movement_lab import vote_links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    runs = 30
    Ltr = np.empty((runs, len(Ztr)), int)
    Lte = np.empty((runs, len(Zte)), int)
    for j in range(runs):
        a, b = vote_links(Ztr, Zte, seed * 1000 + j, maps=1, size=8, passes=100)
        Ltr[j], Lte[j] = a, b
    # joint co-association over the training rows: how often two segments share a group
    eq = (Ltr[:, :, None] == Ltr[:, None, :]).mean(0)
    w, U, d = top_vectors(eq, GROUPS)
    lab = kmeans(unit_rows(U), GROUPS, seed)[0]
    # test rows: align each run's labels to the joint labels, then majority vote per row
    votes = np.empty((runs, len(Zte)), int)
    for j in range(runs):
        M = np.arange(GROUPS)
        for g in range(GROUPS):
            m = Ltr[j] == g
            if m.any():
                M[g] = np.bincount(lab[m], minlength=GROUPS).argmax()
        votes[j] = M[Lte[j]]
    counts = np.stack([(votes == g).sum(0) for g in range(GROUPS)])
    return lab, counts.argmax(0)
