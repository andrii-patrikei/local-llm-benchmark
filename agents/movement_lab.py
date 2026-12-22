"""movement_lab: the real problem behind this project, small enough for agents.

81 children did 7 movement tasks with a motion sensor on the back (crawling twice): 648
segments. Patrikei et al. (2026), Acta Gymnica 56, e2026.004, described every segment by
27 features, in five versions (feature sets), trained a 5x5 self-organizing map on them
WITHOUT the task labels and cut the map into 7 groups. The better the groups match the
tasks for children the map has never seen, the better the method.

A method is a function that never sees a label:

    cluster(Ztr, Zte, seed) -> (group of each training row, group of each test row)

with at most 7 different groups (whole numbers from 0). score() names each group after its
most frequent task among the TRAINING children and counts the hits on the test children.

Only 54 children are in data/movement_dev.npz. The other 27 are kept apart for a final
test. train_map() draws its random numbers like R, so a seed gives the same map as the R
code of github.com/andrii-patrikei/movement_classification_v2026.

    from movement_lab import score, robust_map
    print(score(robust_map, seeds=range(3)))
"""
import multiprocessing
import os

import numpy as np

import som_core

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ("rqa", "autocorr", "spectr", "mix", "tsfresh")
TASKS = {1: "shuttle run", 2: "crawling", 3: "cone shuffle run", 4: "ring collection run",
         5: "position change drill", 6: "hoops passing", 7: "bench jumping"}
GROUPS = 7


# data ---------------------------------------------------------------------------------
def load(name, path=None):
    """(X, y, child) of one feature set: X (n x 27), y task 1..7, child names."""
    if path is None:
        path = next(p for p in ("movement_dev.npz", os.path.join(HERE, "movement_dev.npz"),
                                os.path.join(HERE, "data", "movement_dev.npz")) if os.path.exists(p))
    with np.load(path) as f:
        return f["X_" + name], f["y"], f["child"]


def standardize(A, B):
    """Both parts scaled with the mean and sd of A (the training part)."""
    mu, sd = A.mean(0), A.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    return np.ascontiguousarray((A - mu) / sd), np.ascontiguousarray((B - mu) / sd)


def own_scale(X, child):
    """Every child compared with itself: mean and sd of a feature come from the child's own
    recordings, not from all children. No label is used, but the child must have done several
    different tasks. In R: ave(x, child, FUN = scale)"""
    Z = np.zeros_like(X, dtype=float)
    for c in np.unique(child):
        r = child == c
        if r.sum() > 1:
            sd = X[r].std(0, ddof=1)
            Z[r] = (X[r] - X[r].mean(0)) / np.where(sd > 0, sd, 1)
    return Z


class RRandom:
    """set.seed(), runif() and sample() of R 3.6 and later."""

    def __init__(self, seed):
        x, v = seed & 0xFFFFFFFF, []
        for _ in range(50):
            x = (69069 * x + 1) & 0xFFFFFFFF
        for _ in range(625):
            x = (69069 * x + 1) & 0xFFFFFFFF
            v.append(x)
        self.rs = np.random.RandomState()
        self.rs.set_state(("MT19937", np.array(v[1:], np.uint32), 624))

    def runif(self, n):
        return self.rs.randint(0, 2 ** 32, size=n, dtype=np.uint32) * 2.3283064365386963e-10

    def below(self, n):
        """a random whole number 0..n-1"""
        bits = int(np.ceil(np.log2(n)))
        while True:
            v = 0
            for _ in range(0, bits + 1, 16):
                v = 65536 * v + int(self.runif(1)[0] * 65536)
            v &= (1 << bits) - 1
            if v < n:
                return v

    def shuffled(self, n):
        x, out = list(range(n)), []
        for m in range(n, 0, -1):
            j = self.below(m)
            out.append(x[j])
            x[j] = x[m - 1]
        return out


def folds(child, seed, k=9):
    """k lists of rows; the children are dealt to the folds, so no child is in two of them."""
    names = list(dict.fromkeys(child))
    fold = {names[c]: i % k for i, c in enumerate(RRandom(seed).shuffled(len(names)))}
    f = np.array([fold[c] for c in child])
    return [np.where(f == i)[0] for i in range(k)]


# the map ------------------------------------------------------------------------------
def lattice(size):
    """Distances between the nodes of a size x size hexagonal grid."""
    x, y = np.tile(np.arange(1, size + 1.0), size), np.repeat(np.arange(1, size + 1.0), size)
    x, y = x + 0.5 * (y % 2), y * np.sqrt(3) / 2
    return np.sqrt((x[:, None] - x) ** 2 + (y[:, None] - y) ** 2)


def dist(A, B, manhattan=True):
    """Distances between the rows of A and B, Manhattan or Euclidean."""
    d = A[:, None, :] - B[None]
    return np.abs(d).sum(2) if manhattan else np.sqrt((d * d).sum(2))


def train_map(Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01)):
    """Prototypes (size^2 x 27) of an online SOM on a hexagonal grid, the article's schedule.
    robust: Manhattan winner and a pull clipped at one sd (Patrikei 2026, after Allende et al.
    2004). Otherwise the article's classical map: Euclidean winner, full pull."""
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if robust else 0.0
    if som_core.lib() is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha, float(np.quantile(G, 2 / 3)), robust, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)                   # same loop without a compiler
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = (np.abs(e) if robust else e * e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * (np.clip(e[near], -clip, clip) if robust else e[near])
    return W


# reading groups from a map ------------------------------------------------------------
def pam(D, k=GROUPS):
    """k-medoids on a distance matrix, the same steps as cluster::pam in R."""
    rep, near = np.zeros(len(D), bool), np.full(len(D), D.max() * 1.1 + 1)
    for _ in range(k):
        gain = np.array([-1.0 if rep[i] else np.maximum(near - D[i], 0).sum() for i in range(len(D))])
        new = len(D) - 1 - int(gain[::-1].argmax())                  # ties: the last one, as in R
        rep[new], near = True, np.minimum(near, D[new])
    total = near.sum()
    while True:
        med = np.where(rep)[0]
        a, b = np.sort(D[med], axis=0)[:2] if k > 1 else (D[med][0], np.full(len(D), np.inf))
        best = (1.0, -1, -1)
        for h in np.where(~rep)[0]:
            for i in med:
                dz = np.where(D[i] == a, np.minimum(b, D[h]) - a, np.minimum(D[h] - a, 0)).sum()
                if dz < best[0]:
                    best = (dz, h, i)
        if best[0] >= -16 * np.finfo(float).eps * abs(total):
            break
        rep[best[1]], rep[best[2]], total = True, False, total + best[0]
    med = np.where(rep)[0]
    lab = D[med].argmin(0)
    lab[med] = np.arange(k)
    return lab


def kmeans(U, k, seed, starts=20, rounds=100):
    """Plain k-means with k-means++ starts. Returns (label of each row, centres)."""
    rng, best = np.random.default_rng(seed), (np.inf, None, None)
    for _ in range(starts):
        C = U[[rng.integers(len(U))]]
        while len(C) < k:
            d = ((U[:, None] - C[None]) ** 2).sum(2).min(1)
            C = np.vstack([C, U[rng.choice(len(U), p=d / d.sum()) if d.sum() > 0 else rng.integers(len(U))]])
        lab = None
        for _ in range(rounds):
            new = ((U[:, None] - C[None]) ** 2).sum(2).argmin(1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            C = np.stack([U[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        cost = ((U - C[lab]) ** 2).sum()
        if cost < best[0]:
            best = (cost, lab, C)
    return best[1], best[2]


def links(Z, W, manhattan=True):
    """How many samples have nodes i and j as their best and second-best node (either order).
    The 'connectivity matrix' of Tasdemir & Merenyi (2009): which nodes belong together
    according to the data, not according to the distance between prototypes."""
    two = np.argsort(dist(Z, W, manhattan), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T


def top_vectors(A, k):
    """The k leading eigenvectors of a similarity matrix scaled by its row sums."""
    d = np.sqrt(np.maximum(A.sum(1), 1e-12))
    w, v = np.linalg.eigh(A / d[:, None] / d)
    return w[-k:], v[:, -k:], d


def unit_rows(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)


def read_prototypes(W, manhattan=True):
    """The article's reading: k-medoids on the prototypes. Every node counts the same."""
    return pam(dist(W, W, manhattan))


def read_links(Z, W, seed, manhattan=True):
    """Groups of nodes that are strongly linked by the data (spectral clustering of links())."""
    used = np.unique(dist(Z, W, manhattan).argmin(1))
    U = top_vectors(links(Z, W, manhattan)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
    lab = np.zeros(len(W), int)
    lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
    empty = np.setdiff1d(np.arange(len(W)), used)
    if len(empty):
        lab[empty] = lab[used[dist(W[empty], W[used], manhattan).argmin(1)]]
    return lab


# complete methods ---------------------------------------------------------------------
def classical_map(Ztr, Zte, seed):
    """The article: classical 5x5 map, k-medoids on the prototypes."""
    W = train_map(Ztr, seed, robust=False)
    lab = read_prototypes(W, False)
    return lab[dist(Ztr, W, False).argmin(1)], lab[dist(Zte, W, False).argmin(1)]


def robust_map(Ztr, Zte, seed):
    """Robust 5x5 map (movement_classification_v2026), k-medoids on the prototypes."""
    W = train_map(Ztr, seed)
    lab = read_prototypes(W)
    return lab[dist(Ztr, W).argmin(1)], lab[dist(Zte, W).argmin(1)]


def robust_links(Ztr, Zte, seed, size=5, passes=1000):
    """The same robust map, read through the links between its nodes."""
    W = train_map(Ztr, seed, size, passes=passes)
    lab = read_links(Ztr, W, seed)
    return lab[dist(Ztr, W).argmin(1)], lab[dist(Zte, W).argmin(1)]


def vote_links(Ztr, Zte, seed, maps=10, size=5, passes=200):
    """Several short robust maps vote: two segments are alike if the maps put them into the
    same node or into linked nodes. Then spectral clustering of the segments."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)      # test rows, same space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def kmeans_7(Ztr, Zte, seed):
    """No map at all: k-means with 7 groups."""
    lab, C = kmeans(Ztr, GROUPS, seed, starts=10)
    return lab, dist(Zte, C, False).argmin(1)


def spectral_7(Ztr, Zte, seed, neighbours=10):
    """No map at all: spectral clustering of the segments (features limited to 3 sd)."""
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    D = dist(A, A, False)
    near = np.zeros_like(D)
    np.put_along_axis(near, np.argsort(D, 1)[:, :neighbours], 1, 1)
    lab, _ = kmeans(top_vectors((near + near.T) / 2, GROUPS)[1], GROUPS, seed)
    return lab, lab[dist(B, A, False).argmin(1)]


METHODS = {f.__name__: f for f in (classical_map, robust_map, robust_links, vote_links, kmeans_7, spectral_7)}


# scoring ------------------------------------------------------------------------------
def name_groups(groups, y):
    """The most frequent task of every group (ties: the lower number)."""
    T = np.zeros((int(max(groups)) + 1, 8), int)
    np.add.at(T, (groups, y), 1)
    return T[:, 1:].argmax(1) + 1


def hits(gtr, gte, ytr, yte):
    """True for every test row whose group carries its task's name."""
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    if len(gtr) != len(ytr) or len(gte) != len(yte):
        raise ValueError("cluster() must return one group for every row")
    if len(set(gtr) | set(gte)) > GROUPS or min(gtr.min(), gte.min()) < 0:
        raise ValueError(f"at most {GROUPS} groups, numbered from 0")
    name = np.append(name_groups(gtr, ytr), np.zeros(GROUPS, int))     # a group without training rows is wrong
    return name[np.minimum(gte, len(name) - 1)] == yte


def score(cluster, sets=SETS, seeds=range(3), k=9, jobs=None):
    """Share of segments of unseen children that get the right task, one value per set and
    the mean. Every seed deals the 54 children to k new folds. Uses `jobs` processes
    (default: the environment variable SOM_THREADS, else 1). The rows lie in task order:
    a method must never use row numbers."""
    global _work
    data = {s: load(s) for s in sets}

    def work(part):
        s, seed, te = part
        X, y, _ = data[s]
        tr = np.setdiff1d(np.arange(len(y)), te)
        return hits(*cluster(*standardize(X[tr], X[te]), seed), y[tr], y[te])
    parts = [(s, seed, te) for s in sets for seed in seeds for te in folds(data[s][2], seed, k)]
    jobs = min(jobs or int(os.environ.get("SOM_THREADS", 1)), len(parts))
    if jobs > 1 and hasattr(os, "fork"):
        _work = work                                 # a forked process finds it without pickling
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            ok = pool.map(_run_part, parts, chunksize=1)
    else:
        ok = [work(p) for p in parts]
    out = {s: float(np.concatenate([h for h, p in zip(ok, parts) if p[0] == s]).mean()) for s in sets}
    out["mean"] = float(np.mean([out[s] for s in sets]))
    return out


_work = None


def _run_part(part):
    return _work(part)
