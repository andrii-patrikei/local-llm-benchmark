import numpy as np
from movement_lab import vote_links


def _texture(Z):
    """Three row-wise rhythm/texture columns computed from the 27 given values."""
    m = Z.mean(1, keepdims=True)
    mad = np.abs(Z - m).mean(1, keepdims=True) + 1e-9
    reg = (Z.max(1) - m[:, 0]) / mad[:, 0]          # peak height / mean deviation
    amp = Z.max(1) - Z.min(1)                       # amplitude modulation range
    s = np.sign(np.diff(Z, axis=1))
    burst = ((s[:, :-1] * s[:, 1:]) < 0).sum(1).astype(float)   # sign changes
    return np.stack([reg, amp, burst], 1)


def cluster(Ztr, Zte, seed):
    A, B = _texture(np.asarray(Ztr, float)), _texture(np.asarray(Zte, float))
    mu, sd = A.mean(0), A.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    Ztr = np.clip(np.hstack([Ztr, (A - mu) / sd]), -2, 2)
    Zte = np.clip(np.hstack([Zte, (B - mu) / sd]), -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)