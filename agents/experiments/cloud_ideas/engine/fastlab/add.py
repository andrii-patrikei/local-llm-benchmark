

# Added by the engine of the comparison: the same k-means, compiled. Every bit of the result is the same (check_kmeans.py).
import ctypes as _c
import os as _os

_slow_kmeans, _k = kmeans, _c.CDLL(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "fast_kmeans.so"))
_f, _i = np.ctypeslib.ndpointer(np.float64, flags="C"), np.ctypeslib.ndpointer(np.int64, flags="C")
_k.nearer.argtypes, _k.nearer.restype = [_f, _c.c_int64, _c.c_int64, _f, _f], None
_k.rounds_.argtypes, _k.rounds_.restype = [_f, _c.c_int64, _c.c_int64, _f, _c.c_int64, _c.c_int64, _i], _c.c_double


def kmeans(U, k, seed, starts=20, rounds=100):
    if not (isinstance(U, np.ndarray) and U.ndim == 2 and U.dtype == np.float64 and U.flags.c_contiguous and 1 < U.shape[1] <= 128 and 1 <= k and rounds > 0 and np.isfinite(U).all()):
        return _slow_kmeans(U, k, seed, starts, rounds)
    (n, p), rng, best = U.shape, np.random.default_rng(seed), (np.inf, None, None)
    for _ in range(starts):
        C, d, lab = np.empty((k, p)), np.full(n, np.inf), np.empty(n, np.int64)
        C[0] = U[rng.integers(n)]
        for j in range(1, k):
            _k.nearer(U, n, p, C[j - 1], d)
            s = d.sum()
            C[j] = U[rng.choice(n, p=d / s) if s > 0 else rng.integers(n)]
        cost = _k.rounds_(U, n, p, C, k, rounds, lab)
        if cost < best[0]:
            best = (np.float64(cost), lab, C)
    return best[1], best[2]
