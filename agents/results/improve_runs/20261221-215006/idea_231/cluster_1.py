import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Zc = Ztr - Ztr.mean(0)
    sd = Zc.std(0, ddof=1)
    C = Zc.T @ Zc / max(len(Zc) - 1, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = C / np.outer(sd, sd)
        R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    w = 1.0 / (1.0 + (R.sum(1) - 1.0))
    w = w / w.mean()
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)