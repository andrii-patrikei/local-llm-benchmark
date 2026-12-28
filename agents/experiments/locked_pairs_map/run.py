"""Look 7 at the 27 locked children: does the pairs map hold on children that were never used for it?

Everything here was fixed on Dec 28, 2026, before the look. The method is the one of examples/pairs_map.md, step by step, with fixed starts, so
there is no luck in it and nothing to choose. Four programs (two by Claude, two by Muse) agree on its results for the 54 children.

  All maps learn from the 54 children for development. Every recording of the 27 locked children is placed alone, 8 for each child, 216 in all.
  usual map          Euclidean distance, 7 groups by average distance
  simple trick       every channel divided by its own power, then the usual map, groups by distance
  trick and walks    the same, but with the borders of the pairs map
  pairs map          the new one
  with labels        LDA, sees all task names of the 54 children. For comparison only

Rule. Main number: right task BY GROUP, pairs map against usual map.
  confirmed       the pairs map has at least 85% right, and more children are better than worse with p < 0.01 (sign test over the children, two-sided)
  partly          better with p < 0.01, but below 85%
  not confirmed   everything else
All other numbers are reported, whatever they are, and change nothing in the verdict. The map is not changed after the look.

  python experiments/locked_pairs_map/run.py physical_exercise.csv              # rehearsal, only the 54 children: is the program right?
  python experiments/locked_pairs_map/run.py physical_exercise.csv --look-7     # THE LOOK. Works once
"""
import argparse
import csv
import datetime as dt
import json
import os
import sys
from itertools import combinations
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(os.path.dirname(HERE))
LOG, OUT = os.path.join(AGENTS, "results", "locked_log.md"), os.path.join(HERE, "result.json")
CHANNELS = ["accelerometer_x", "accelerometer_y", "accelerometer_z", "gyroscope_x", "gyroscope_y", "gyroscope_z"]
KEY = {"usual map": [363, 260], "pairs map": [414, 404]}                     # 9 folds of the 54 children, by node and by group
METHODS = ["usual map", "simple trick", "trick and walks", "pairs map", "with labels"]
GRID = np.array([(i // 5, i % 5) for i in range(25)])
GRID2 = ((GRID[:, None] - GRID[None]) ** 2).sum(2)


def names(part):
    with np.load(os.path.join(AGENTS, "data", f"movement_{part}.npz")) as f:
        return sorted(set(map(str, f["child"])))


def recordings(raw, kids):
    """Looks of the children in kids and of nobody else: looks, recording of each look, child and task of each recording."""
    parts, kids = {}, set(kids)
    with open(raw, encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        head = next(rows)
        who, what, at = head.index("student_id"), head.index("activity_id"), [head.index(c) for c in CHANNELS]
        for r in rows:
            if r[who] in kids:
                parts.setdefault((r[who], int(r[what])), []).append([float(r[i]) for i in at])
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    Q, rec = [], []
    for n, x in enumerate(map(np.array, parts.values())):
        for s in range(0, len(x) - 399, 200):
            w = x[s:s + 400]
            p = np.abs(np.fft.rfft((w - w.mean(0)) * hann[:, None], axis=0)[1:41]) ** 2 / (100 * (hann ** 2).sum())
            Q.append(np.r_[np.log10(p + 1e-6).T.ravel(), w.mean(0)[:3]])
            rec.append(n)
    order = sorted({k[0] for k in parts})
    return np.array(Q), np.array(rec), np.array([order.index(k[0]) for k in parts]), np.array([2 if k[1] == 8 else k[1] for k in parts])


def d2(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1) - 2 * A @ B.T, 0)


def near(A, W):
    return d2(A, W).argmin(1)


def train(Z):
    W = Z[np.arange(25) * len(Z) // 25].copy()
    for t in range(50):
        h = np.exp(-GRID2[:, near(Z, W)] / (2 * (2.5 - 2 * t / 49) ** 2))
        W = h @ Z / h.sum(1, keepdims=True)
    return W


def ruler(A, child, moment, kappa):
    own = A.copy()
    for k in np.unique(child):
        own[child == k] -= A[child == k].mean(0)
    v, E = np.linalg.eigh(np.cov(A.T) - kappa * own.T @ own / (len(A) - len(np.unique(child))))
    R = (E * np.maximum(v, 0)) @ E.T + moment
    return np.linalg.cholesky(np.linalg.inv(R + 0.03 * np.trace(R) / len(R) * np.eye(len(R))))


def info(S, g, k):
    def xlogx(v):
        v = v[v > 0]
        return (v * np.log(v)).sum()
    one = np.eye(k)[g]
    m = one.T @ S @ one
    return xlogx(m) - 2 * xlogx(m.sum(1))


def cut_walks(W, node, look_node, rec, n):
    C = np.zeros((25, 25))
    for i in range(n):
        v = np.bincount(look_node[rec == i], minlength=25).astype(float)
        if v.sum() > 1:
            C += (np.outer(v, v) - np.diag(v)) / (v.sum() * (v.sum() - 1))
    D = d2(W, W)
    np.fill_diagonal(D, np.inf)
    K = np.exp(-D / (2 * np.median(D.min(1))))
    K = (np.bincount(node, minlength=25) + 1e-9)[:, None] * K / K.sum(1, keepdims=True)
    K = K + K.T
    S = C / C.sum() + 0.2 * K / K.sum()
    S = (S + S.T) / (2 * S.sum())
    g = np.arange(25)

    def joined(p):
        return np.unique(np.where(g == p[1], p[0], g), return_inverse=True)[1]
    for k in range(24, 6, -1):
        g = joined(max(combinations(range(k + 1), 2), key=lambda p: info(S, joined(p), k)))
    v, moved = info(S, g, 7), True
    while moved:
        moved = False
        for i in range(25):
            for h in range(7):
                u = g.copy()
                u[i] = h
                if h != g[i] and (w := info(S, u, 7)) > v + 1e-12:
                    g, v, moved = u, w, True
    return g


def cut_distance(W):
    D, G = np.sqrt(d2(W, W)), [[i] for i in range(25)]
    while len(G) > 7:
        a, b = min(combinations(range(len(G)), 2), key=lambda p: D[np.ix_(G[p[0]], G[p[1]])].mean())
        G[a] += G.pop(b)
    return np.array([next(k for k, g in enumerate(G) if i in g) for i in range(25)])


def pairs_map(A, L, rec, child):
    E = L - A[rec]
    moment, kappas, other = E.T @ E / (len(L) - len(A)) / (len(L) / len(A)), [1.0], ~np.eye(len(A), dtype=bool)
    for i in range(3):
        R = ruler(A, child, moment, np.mean(kappas))
        W = train(A @ R)
        node = near(A @ R, W)
        g = cut_walks(W, node, near(L @ R, W), rec, len(A))
        same, own = g[node][:, None] == g[node], child[:, None] == child
        kappas = (kappas if i else []) + [(1 - same[~own].mean()) / max(1 - same[own & other].mean(), 0.2)]
    return R, W, node, g


def right(place, test_place, y, y_test):
    votes = np.zeros((25, 8), int)
    np.add.at(votes, (place, y), 1)
    return np.where(votes.sum(1) > 0, votes.argmax(1), -1)[test_place] == y_test


def compare(learn, test):
    """Learn from the recordings of learn, place those of test. {method: [right by node, right by group]} for each test recording."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    out = {}

    def scaled(own_power):
        def look(Q):
            if not own_power:
                return Q
            Q = Q.copy()
            for c in range(6):
                Q[:, 40 * c:40 * c + 40] -= np.log10((10 ** Q[:, 40 * c:40 * c + 40]).sum(1, keepdims=True))
            return Q

        def mean(Q, rec):
            return np.array([Q[rec == i].mean(0) for i in range(rec.max() + 1)])
        L, T = look(learn[0]), look(test[0])
        A, B = mean(L, learn[1]), mean(T, test[1])
        mu, sd = A.mean(0), A.std(0, ddof=1)
        return (A - mu) / sd, (L - mu) / sd, (B - mu) / sd
    rec, child, y, yt = learn[1], learn[2], learn[3], test[3]
    for name, trick in (("usual map", False), ("simple trick", True)):
        A, L, B = scaled(trick)
        W = train(A)
        a, b, g = near(A, W), near(B, W), cut_distance(W)
        out[name] = [right(a, b, y, yt), right(g[a], g[b], y, yt)]
        if trick:
            g = cut_walks(W, a, near(L, W), rec, len(A))
            out["trick and walks"] = [out[name][0], right(g[a], g[b], y, yt)]
    A, L, B = scaled(False)
    R, W, a, g = pairs_map(A, L, rec, child)
    b = near(B @ R, W)
    out["pairs map"] = [right(a, b, y, yt), right(g[a], g[b], y, yt)]
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(A, y).predict(B) == yt
    out["with labels"] = [lda, lda]
    return out


def part(data, keep):
    """The recordings of some children."""
    Q, rec, child, y = data
    r = np.isin(child, keep)
    return Q[r[rec]], (np.cumsum(r) - 1)[rec[r[rec]]], child[r], y[r]


def sign_test(a, b, child):
    better, worse = 0, 0
    for k in np.unique(child):
        better += a[child == k].sum() > b[child == k].sum()
        worse += a[child == k].sum() < b[child == k].sum()
    n = better + worse
    return int(better), int(worse), min(1.0, 2 * sum(comb(n, i) for i in range(max(better, worse), n + 1)) / 2 ** n) if n else 1.0


def verdict(share, better, worse, p):
    if better > worse and p < 0.01:
        return "confirmed" if share >= 0.85 else "partly"
    return "not confirmed"


def report(res, child):
    n, L = len(child), ["| Method | By node | By group |", "|---|---|---|"]
    for m in METHODS:
        a, b = (int(v.sum()) for v in res[m])
        L.append(f"| {m} | {a} of {n} ({100 * a / n:.1f}%) | {b} of {n} ({100 * b / n:.1f}%) |")
    share, tests = res["pairs map"][1].mean(), {}
    for m in METHODS[:3]:
        better, worse, p = tests[m] = sign_test(res["pairs map"][1], res[m][1], child)
        L.append(("\n" if m == METHODS[0] else "") + f"Pairs map against {m}, by group: {better} children better, {worse} worse, p = {p:.2g}")
    v = verdict(share, *tests["usual map"])
    return "\n".join(L) + f"\n\nBy the rule: **{v}**", v


def rehearse(raw):
    data = recordings(raw, names("dev"))
    child, total = data[2], {m: [[], []] for m in METHODS}
    who = []
    for f in range(9):
        test = [k for k in range(54) if k % 9 == f]
        res = compare(part(data, [k for k in range(54) if k % 9 != f]), part(data, test))
        who.append(child[np.isin(child, test)])
        for m in METHODS:
            for i in (0, 1):
                total[m][i].append(res[m][i])
        print(f"part {f + 1} of 9", flush=True)
    total = {m: [np.concatenate(v) for v in p] for m, p in total.items()}
    print("\nRehearsal: only the 54 children for development, 9 parts\n\n" + report(total, np.concatenate(who))[0])
    got = {m: [int(v.sum()) for v in total[m]] for m in KEY}
    if got != KEY:
        raise SystemExit(f"\nThe program is NOT right here: {got} instead of {KEY}. Do not look.")
    print("\nThe program gives the known numbers. No locked child was read.")


def look(raw):
    with open(LOG, encoding="utf-8") as f:
        old = f.read()
    if "## Look 7" in old or os.path.exists(OUT):
        raise SystemExit("Look 7 has been done. It works only once, the result is in results/locked_log.md.")
    dev, locked = names("dev"), names("locked")
    if len(dev) != 54 or len(locked) != 27 or set(dev) & set(locked):
        raise SystemExit("The two lists of children are not right. Nothing was read.")
    learn, test = recordings(raw, dev), recordings(raw, locked)
    if (len(learn[2]), len(test[2])) != (432, 216):
        raise SystemExit("The file does not have 8 recordings for every child. Nothing was calculated.")
    text, v = report(res := compare(learn, test), test[2])
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        per_child = {m: [[int(r[test[2] == k].sum()) for k in range(27)] for r in res[m]] for m in METHODS}
        f.write(json.dumps({"date": dt.datetime.now().isoformat(timespec="minutes"), "verdict": v, "right_of_8_per_child_by_node_and_by_group": per_child}) + "\n")
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"\n## Look 7: {dt.datetime.now():%Y-%m-%d %H:%M}, experiments/locked_pairs_map\n\nThe pairs map on raw signals, learned from the 54 children, each of the 216 recordings placed alone. Methods and rule fixed in\nadvance ([the program](../experiments/locked_pairs_map/run.py)).\n\n{text}\n")
    print("\nLook 7: the 27 locked children\n\n" + text + "\n\nSave it: git add results experiments && git commit -m 'Look 7: the pairs map on the locked children' && git push")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", help="physical_exercise.csv")
    ap.add_argument("--look-7", action="store_true", dest="look")
    a = ap.parse_args()
    (look if a.look else rehearse)(a.raw)
    sys.exit(0)
