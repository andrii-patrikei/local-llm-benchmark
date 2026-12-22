"""Recheck tasks/som_iris/findings.md with 1,000 seeds per setting (the compiled lab makes
that cheap; most findings were first seen on 10 to 40 seeds).

A finding is only as good as its number of seeds. "No difference in 30 seeds" can simply
mean "too few seeds", and the findings are shown to every agent as established facts.

  python experiments/findings_recheck.py              # about 2 minutes on 2 cores
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from som_lab import distances, evaluate_many, load_iris, train_many, train_som  # noqa: E402

X, XZ, Y = load_iris()
SP = {s: Y == s for s in ("setosa", "versicolor", "virginica")}


def maps(n, data=XZ, first=0, **kw):
    return train_many(data, range(first, first + n), threads=os.cpu_count(), **kw)


def metrics(Ws, rows=8, cols=5):
    return evaluate_many(XZ, Ws, Y, rows, cols)


def pm(v):
    return f"{np.mean(v):.4f}"


def diff(a, b):
    """mean difference b - a over the same seeds, with its standard error"""
    d = b - a
    return f"{d.mean():+.4f} (standard error {d.std(ddof=1) / len(d) ** 0.5:.4f})"


def patches(cells, rows, cols, eight=False):
    """Number of connected groups among grid cells."""
    left, n = set(cells), 0
    while left:
        n, todo = n + 1, [left.pop()]
        while todo:
            r, c = divmod(todo.pop(), cols)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    k = (r + dr) * cols + c + dc
                    if (dr or dc) and (eight or not (dr and dc)) and 0 <= r + dr < rows and 0 <= c + dc < cols and k in left:
                        left.remove(k)
                        todo.append(k)
    return n


def rank_corr(a, b):
    ra, rb = (np.argsort(np.argsort(v)).astype(float) for v in (a, b))
    return np.corrcoef(ra, rb)[0, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=1000)
    n = ap.parse_args().seeds
    L = [f"# Findings rechecked with {n:,} seeds", "",
         "| Finding (first seeds) | Recheck |", "|---|---|"]

    def row(text, result):
        L.append(f"| {text} | {result} |")
        print(f"- {text}\n    {result}", flush=True)
    Ws = maps(n)
    B = metrics(Ws)
    te0 = B["te"]
    row("TE ranges from 0 to about 0.047, mean about 0.016", f"0 to {te0.max():.3f}, mean {pm(te0)}; exactly 0 in {np.mean(te0 == 0):.0%} of seeds")
    U, N = maps(n, init="uniform"), maps(n, init="normal")
    row("The start is forgotten: init normal or uniform give the same QE and TE per seed",
        f"normal: same weights in {np.mean([np.array_equal(a, b) for a, b in zip(Ws, N)]):.1%} of seeds; same QE for normal "
        f"{np.mean(metrics(N)['qe'] == B['qe']):.1%}, uniform {np.mean(np.isclose(metrics(U)['qe'], B['qe'], atol=1e-12)):.1%}")
    m = metrics(maps(n, sigma=(3.0, 1.0)))
    row("Final sigma 1.0: TE 0.016 -> 0.002, QE 0.37 -> 0.48 (30)", f"TE {pm(te0)} -> {pm(m['te'])}, QE {pm(B['qe'])} -> {pm(m['qe'])}")
    m = metrics(maps(n, rows=10, cols=4), 10, 4)
    row("10x4 instead of 8x5: no consistent TE difference (30)", f"TE {pm(te0)} -> {pm(m['te'])}: {diff(te0, m['te'])}; QE {diff(B['qe'], m['qe'])}")
    row("Nodes used 34 to 37, unrelated to TE (60)", f"{B['nodes_used'].min()} to {B['nodes_used'].max()}; correlation with TE "
        f"{np.corrcoef(B['nodes_used'], te0)[0, 1]:+.2f}, with purity {np.corrcoef(B['nodes_used'], B['purity'])[0, 1]:+.2f}")
    W5 = maps(n, sigma=(5.0, 0.5))
    m = metrics(W5)
    row("Starting sigma 5.0: TE unchanged, QE +0.011, no purity cost (20 to 40)",
        f"TE {diff(te0, m['te'])}; QE {diff(B['qe'], m['qe'])}; purity {diff(B['purity'], m['purity'])}")

    def one_region(maps_, sp, eight):
        return np.mean([patches(set(distances(XZ[SP[sp]], W).argmin(1)), 8, 5, eight) == 1 for W in maps_])
    row("Versicolor forms one connected region with starting sigma 5.0 in 20/20 seeds",
        f"sides only: {one_region(W5, 'versicolor', False):.1%} of seeds (sigma 3.0: {one_region(Ws, 'versicolor', False):.1%}); "
        f"with diagonals: {one_region(W5, 'versicolor', True):.1%} (sigma 3.0: {one_region(Ws, 'versicolor', True):.1%})")
    m = metrics(maps(n, sigma=(3.0, 1.5)))
    row("Final sigma 1.5: TE near 0, QE +0.20 (25)", f"TE {pm(m['te'])}, QE {diff(B['qe'], m['qe'])}, purity {diff(B['purity'], m['purity'])}")
    q = {s: metrics(maps(n, steps=s)) for s in (500, 2000, 5000, 20000)}
    q[10000] = B
    row("QE for 500 / 2,000 / 5,000 / 10,000 / 20,000 steps: 0.51 / 0.43 / 0.40 / 0.37 / 0.35; TE 0.005 to 0.026 (20)",
        "QE " + " / ".join(pm(q[s]["qe"]) for s in sorted(q)) + "; TE " + " / ".join(pm(q[s]["te"]) for s in sorted(q)))
    m = metrics(maps(n, alpha=(0.5, 0.1)))
    row("Final alpha 0.1: QE 0.372 -> 0.332, TE 0.017 -> 0.033, purity does not change reliably (40)",
        f"QE {pm(B['qe'])} -> {pm(m['qe'])}, TE {pm(te0)} -> {pm(m['te'])}, purity {diff(B['purity'], m['purity'])}")
    wrong, corner, edge, empty, npatch, along, across, grad = [], 0, 0, 0, [], [], [], []
    rows, cols = np.divmod(np.arange(40), 5)
    rim = (rows == 0) | (rows == 7) | (cols == 0) | (cols == 4)
    for W in Ws:
        b = distances(XZ, W).argmin(1)
        for k in np.unique(b):
            names, c = np.unique(Y[b == k], return_counts=True)
            wrong += [(Y[i], names[c.argmax()], i) for i in np.where((b == k) & (Y != names[c.argmax()]))[0]]
        free = np.setdiff1d(np.arange(40), b)
        empty += len(free)
        edge += rim[free].sum()
        corner += np.isin(free, [0, 4, 35, 39]).sum()
        npatch.append(patches(free, 8, 5, True))
        along.append(abs(np.corrcoef(rows, W[:, 2])[0, 1]))
        across.append(abs(np.corrcoef(cols, W[:, 2])[0, 1]))
    vv = [w for w in wrong if "setosa" not in w[:2]]
    others = sorted({int(w[2]) for w in wrong if "setosa" in w[:2]})
    row("232 of 233 mismatches are versicolor/virginica, two thirds of them virginica; the exception is setosa 41 (40)",
        f"{len(vv):,} of {len(wrong):,} ({len(vv) / len(wrong):.2%}); {np.mean([w[0] == 'virginica' for w in vv]):.0%} are virginica; "
        f"flowers in the exceptions: {others}")
    row("Empty nodes: 24% on the rim, never a corner (100)", f"{edge / empty:.0%} on the rim; {corner} of {empty:,} empty nodes are corners")
    row("Empty nodes form at most 2 patches in 17 of 20 seeds", f"{np.mean(np.array(npatch) <= 2):.0%} of seeds (diagonals count as touching)")
    row("Petal length follows the long side: |r| 0.96 with the row, 0.12 with the column (60)",
        f"{np.mean(along):.2f} and {np.mean(across):.2f}; the row is stronger in {np.mean(np.array(along) > across):.1%} of seeds")
    idx = np.concatenate([np.repeat(np.where(SP["setosa"])[0], 4), np.where(~SP["setosa"])[0]])

    def own(W, sp):
        b = distances(XZ, W).argmin(1)
        return len(set(b[SP[sp]]) - set(b[~SP[sp]]))
    k = min(n, 300)
    more = maps(k, data=XZ[idx])
    row("A species shown 4 times as often wins about twice as many nodes (setosa 10 -> 21, 10 seeds)",
        f"{np.mean([own(W, 'setosa') for W in Ws[:k]]):.1f} -> {np.mean([own(W, 'setosa') for W in more]):.1f} ({k} seeds)")
    out = os.path.join(HERE, "findings_recheck")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
