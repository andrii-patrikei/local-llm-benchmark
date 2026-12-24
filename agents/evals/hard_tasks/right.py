"""The right answers of the hard exam, worked out a second time: slow, in Python, with other methods than the programs in key/.

  python evals/hard_tasks/right.py             # works everything out (about 3 minutes) and compares it with answers.json and answers.npz
  python evals/hard_tasks/right.py --save      # writes the two files. With names of tasks behind it only those are worked out

The programs in key/ (C++ and Julia) have to give the same numbers, evals/hard_exam.py --check tests that. So every answer comes from three
programs and two methods:
  deepzoom     here one orbit with big numbers and small differences from it in double precision, in key/ every point with big numbers
  buddhabrot   here all points together with NumPy, there one after the other
  islands      here the upper half only and runs that pass on their smallest number, there the whole picture and union-find
  centres      checked with a proof: evals/hard_exam.py counts them, see right_centres
  doubling     here Newton with 60 digits up to 2^13 steps, there halving the interval with 34 digits up to 2^10
  recurrence   here whole rows and diagonals with NumPy, there bits
  dtwsom       here NumPy over all nodes at the same time, there node after node
  hexsom       here the neighbours by the rule of the grid, there by their distance
"""
import csv
import hashlib
import json
import os
import sys
import time
from decimal import Decimal as D
from decimal import getcontext
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def lines(name):
    with open(os.path.join(HERE, "input", name), encoding="utf-8") as f:
        return list(csv.reader(f))[1:]


def deepzoom():
    with open(os.path.join(HERE, "input", "centre.txt"), encoding="utf-8") as f:
        text = f.read().split()
    bits, steps = 320, 5000
    x, y = (int(Fraction(text[i]) * 2 ** bits) for i in (1, 3))
    a = b = 0
    X, Y = [0.0], [0.0]                                       # the orbit of the middle, with 96 digits. The middle lies inside, so it never ends
    for _ in range(steps):
        a, b = (a * a - b * b >> bits) + x, (2 * a * b >> bits) + y
        X.append(a / (1 << bits))
        Y.append(b / (1 << bits))
    X, Y = np.array(X), np.array(Y)
    j, i = np.meshgrid(np.arange(240), np.arange(160))
    cx, cy = (j.ravel() - 120) * 3e-52, (80 - i.ravel()) * 3e-52
    out, left, m = np.zeros(cx.size, np.uint16), np.arange(cx.size), np.zeros(cx.size, int)
    u, v = np.zeros(cx.size), np.zeros(cx.size)                # how far each point is from the orbit
    for n in range(1, steps + 1):
        p, q = X[m], Y[m]
        u, v = 2 * (p * u - q * v) + u * u - v * v + cx, 2 * (p * v + q * u) + 2 * u * v + cy
        m = m + 1
        p, q = X[m] + u, Y[m] + v
        far = p * p + q * q
        gone, close = far > 4, far < u * u + v * v             # closer to 0 than to the orbit: start again at the beginning of the orbit
        u, v, m = np.where(close, p, u), np.where(close, q, v), np.where(close, 0, m)
        if gone.any():
            out[left[gone]] = n
            left, cx, cy, u, v, m = (w[~gone] for w in (left, cx, cy, u, v, m))
    return {"inside": int((out == 0).sum()), "smallest": int(out[out > 0].min()), "total": int(out.sum())}, {"counts": out.reshape(160, 240)}


def buddhabrot():
    x, y = np.meshgrid(-2 + (np.arange(2048) + 0.5) / 512, (np.arange(-1024, 1024) + 0.5) / 512)
    x, y = x.ravel(), y.ravel()
    q = (x - 0.25) ** 2 + y * y
    keep = (q * (q + x - 0.25) >= 0.2499 * y * y) & ((x + 1) ** 2 + y * y >= 0.0624)       # the two largest parts never leave
    x, y = x[keep], y[keep]
    end, left, a, b = np.zeros(x.size, int), np.arange(x.size), np.zeros(x.size), np.zeros(x.size)
    for n in range(1, 5001):
        a, b = a * a - b * b + x[left], 2 * a * b + y[left]
        gone = a * a + b * b > 4
        end[left[gone]] = n
        left, a, b = left[~gone], a[~gone], b[~gone]
    maps, starts = np.zeros((3, 400 * 400), np.int64), []
    for m, (low, high) in enumerate(((1, 50), (51, 500), (501, 5000))):
        left = np.flatnonzero((end >= low) & (end <= high))
        starts.append(left.size)
        a, b = np.zeros(left.size), np.zeros(left.size)
        for n in range(1, high + 1):
            a, b = a * a - b * b + x[left], 2 * a * b + y[left]
            row, col = np.floor((a + 2) * 128), np.floor((b + 1.5625) * 128)
            there = (row >= 0) & (row < 400) & (col >= 0) & (col < 400)
            maps[m] += np.bincount((row[there] * 400 + col[there]).astype(int), minlength=160000)
            on = end[left] > n
            left, a, b = left[on], a[on], b[on]
    maps = maps.cumsum(0).reshape(3, 400, 400)
    numbers = {"starts": np.cumsum(starts).tolist(), "visits": maps.sum((1, 2)).tolist(), "largest": maps.max((1, 2)).tolist(),
               "sha256": hashlib.sha256(maps.astype("<u4").tobytes()).hexdigest()}
    return numbers, {"blocks": maps.reshape(3, 80, 5, 80, 5).sum((2, 4)).astype(np.uint32)}


def islands():
    """Only the rows down to the real axis. The rest is its mirror image, the axis itself is all land from -2 to 0.25."""
    runs, total = [], 0
    for first in range(0, 10241, 64):
        rows = np.arange(first, min(first + 64, 10241))
        x, y = np.meshgrid(-2 + np.arange(20480) / 8192, (10240 - rows) / 8192)
        x, y = x.ravel(), y.ravel()
        q = (x - 0.25) ** 2 + y * y
        land = np.ones(x.size, bool)
        left = np.flatnonzero((q * (q + x - 0.25) >= 0.2499 * y * y) & ((x + 1) ** 2 + y * y >= 0.0624))
        x, y, a, b = x[left], y[left], np.zeros(left.size), np.zeros(left.size)
        weight = np.where(rows == 10240, 1, 2)                 # each row stands for itself and its mirror image
        for n in range(1, 1001):
            a, b = a * a - b * b + x, 2 * a * b + y
            gone = a * a + b * b > 4
            if gone.any():
                land[left[gone]] = False
                total += n * int(weight[left[gone] // 20480].sum())
                left, x, y, a, b = (w[~gone] for w in (left, x, y, a, b))
        edge = np.diff(np.pad(land.reshape(-1, 20480).astype(np.int8), ((0, 0), (1, 1))), axis=1)
        (r, begin), (_, end) = np.nonzero(edge == 1), np.nonzero(edge == -1)
        runs.append(np.stack([r + first, begin, end - 1], 1))
    runs = np.concatenate(runs)
    row, begin, end = runs.T
    from_row = np.searchsorted(row, np.arange(10243))
    pairs = []
    for r in range(1, 10241):                                  # which runs of two rows lie above each other
        up, down = slice(from_row[r - 1], from_row[r]), slice(from_row[r], from_row[r + 1])
        low, high = np.searchsorted(end[up], begin[down]), np.searchsorted(begin[up], end[down], side="right")
        for k in np.flatnonzero(high > low):
            pairs += [(from_row[r - 1] + m, from_row[r] + k) for m in range(low[k], high[k])]
    p, q = np.array(pairs).T
    name = np.arange(len(runs))
    while True:                                                # every run takes the smallest number that it can reach
        new = name.copy()
        np.minimum.at(new, p, name[q])
        np.minimum.at(new, q, name[p])
        new = np.minimum(new, new[new])
        if (new == name).all():
            break
        name = new
    out, single, number, land = [], 0, 0, 0
    order = np.argsort(name, kind="stable")
    for part in np.split(order, np.flatnonzero(np.diff(name[order])) + 1):
        size, top, bottom = int((end[part] - begin[part] + 1).sum()), int(row[part].min()), int(row[part].max())
        box = [int(begin[part].min()), int(end[part].max())]
        if bottom == 10240:                                    # touches the axis: together with its mirror image one island
            size = 2 * size - int((end[part] - begin[part] + 1)[row[part] == 10240].sum())
            out.append([size, *box, top, 20480 - top])
            number, single, land = number + 1, single + (size == 1), land + size
        else:
            out += [[size, *box, top, bottom], [size, *box, 20480 - bottom, 20480 - top]]
            number, single, land = number + 2, single + 2 * (size == 1), land + 2 * size
    out.sort(key=lambda i: (-i[0], i[3], i[1]))
    return {"land": land, "islands": number, "single": single, "total": total}, {"islands": np.array(out[:200], np.int32)}


def centres():
    """How many there must be. All c with z12 = 0 are 2^11 different numbers, those with a smaller period (1, 2, 3, 4, 6) go away."""
    number = {}
    for p in (1, 2, 3, 4, 6, 12):
        number[p] = 2 ** (p - 1) - sum(number[d] for d in number if p % d == 0)
    return {"centres": number[12], "real": (2 ** 12 - 2 ** 4) // 24}, {}       # the second one: Metropolis, Stein and Stein, OEIS A000048


def doubling():
    getcontext().prec = 60

    def orbit(a, steps):
        x = d = D(0)
        for _ in range(steps):
            cube = x * x * x
            x, d = 1 - a * cube * x, -cube * x - 4 * a * cube * d
        return x, d
    a, delta = [D(0), D(1), D("1.5")], [D(0), D(0), D(0), D(5)]
    for n in range(2, 14):
        if n > 2:
            a.append(a[-1] + (a[-1] - a[-2]) / (delta[-1] if n > 3 else D("6.4")))
        for _ in range(12):
            x, d = orbit(a[n], 2 ** n)
            a[n] -= x / d
        assert abs(orbit(a[n], 2 ** (n - 1))[0]) > D("1e-4") and a[n] > a[n - 1]                # not the shorter cycle again
        if n > 2:
            delta = delta[:n] + [(a[n - 1] - a[n - 2]) / (a[n] - a[n - 1])]
    p, q = delta[12] - delta[11], delta[13] - delta[12]
    best = delta[13] + q * q / (p - q)
    return {"a": [f"{v:.40f}" for v in a[1:11]], "delta": [f"{v:.20f}" for v in [D(0), D(0)] + delta[3:11]], "delta_limit": float(best), "a_limit": f"{a[13] + (a[13] - a[12]) / (best - 1):.20f}"}, {}


def recurrence():
    s = np.array([int(r[0]) for r in lines("signal.csv")])
    n = len(s) - 50
    V = np.stack([s[:n], s[25:25 + n], s[50:50 + n]])

    def run_lengths(row):
        edge = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        return edge[1::2] - edge[::2]
    diagonal, vertical, bits, degree = np.zeros(n + 1, int), np.zeros(n + 1, int), np.zeros((n, (n + 63) // 64), np.uint64), np.zeros(n, int)
    for lag in range(118, n):
        diagonal += np.bincount(run_lengths((abs(V[:, lag:] - V[:, :n - lag]) <= 1400).all(0)), minlength=n + 1)
    for i in range(n):
        near = (abs(V - V[:, i:i + 1]) <= 1400).all(0)
        near[max(0, i - 117):i + 118] = False
        vertical += np.bincount(run_lengths(near), minlength=n + 1)
        degree[i] = near.sum()
        bits[i] = np.frombuffer(np.packbits(np.pad(near, (0, -n % 64)), bitorder="little").tobytes(), "<u8")
    closed = 0
    for i in range(n):
        near = np.flatnonzero(np.unpackbits(bits[i].view(np.uint8), bitorder="little")[:n])
        closed += int(np.bitwise_count(bits[near] & bits[i]).sum())
    ones, L = int(degree.sum()), np.arange(n + 1)
    d, v = np.where(L >= 20, diagonal, 0), np.where(L >= 5, vertical, 0)
    p = d[d > 0] / d.sum()
    allowed = sum(2 * (n - k) for k in range(118, n))
    return {"ones": ones, "rate": ones / allowed, "determinism": 2 * int((L * d).sum()) / ones, "diagonal_mean": (L * d).sum() / d.sum(), "diagonal_max": int(L[diagonal > 0].max()),
            "entropy": float(-(p * np.log(p)).sum()), "laminarity": int((L * v).sum()) / ones, "vertical_mean": (L * v).sum() / v.sum(), "vertical_max": int(L[vertical > 0].max()),
            "transitivity": closed / int((degree * (degree - 1)).sum())}, {}


def dtwsom():
    X, kind = {}, {}
    for r, name, _, a, b in lines("recordings.csv"):
        X.setdefault(int(r), []).append((float(a), float(b)))
        kind[int(r)] = name
    X = [np.array(X[r]) for r in range(90)]
    start, order = [int(r[0]) for r in lines("start.csv")], [int(r[0]) for r in lines("order.csv")]
    W = np.array([[np.interp(np.arange(48) * (len(X[r]) - 1) / 47, np.arange(len(X[r])), X[r][:, c]) for c in (0, 1)] for r in start]).transpose(1, 2, 0)      # channel, step, node
    cells = {n: [(i, j) for i in range(48) for j in range(n) if 5 * abs(i * (n - 1) - j * 47) <= 47 * (n - 1)] for n in {len(x) for x in X}}

    def sums(x):
        cost, S = ((W[:, :, None, :] - x.T[:, None, :, None]) ** 2).sum(0), np.full((49, len(x) + 1, 20), np.inf)      # one more row and column in front
        S[0, 0] = 0
        for i, j in cells[len(x)]:
            S[i + 1, j + 1] = cost[i, j] + np.minimum(np.minimum(S[i, j], S[i, j + 1]), S[i + 1, j])
        return S
    row, col = np.divmod(np.arange(20), 5)
    for t, r in enumerate(order):
        x, S = X[r], sums(X[r])
        best = int(S[-1, -1].argmin())
        part = t / (len(order) - 1)
        rate = 0.5 * (0.02 / 0.5) ** part * np.exp(-((row - row[best]) ** 2 + (col - col[best]) ** 2) / (2 * (2.5 * (0.4 / 2.5) ** part) ** 2))
        for k in range(20):
            T, i, j = S[:, :, k].tolist(), 48, len(x)
            joined = [[] for _ in range(48)]
            while i and j:
                joined[i - 1].append(j - 1)
                choice = [T[i - 1][j - 1], T[i - 1][j], T[i][j - 1]]
                go = choice.index(min(choice))
                i, j = i - (go < 2), j - (go != 1)
            goal = np.array([x[js].mean(0) for js in joined]).T
            W[:, :, k] += rate[k] * (goal - W[:, :, k])
    E = np.sqrt(np.array([sums(x)[-1, -1] for x in X]))
    best, second = np.argsort(E, 1, kind="stable")[:, :2].T
    most = sum(max(sum(kind[r] == name for r in np.flatnonzero(best == b)) for name in set(kind.values())) for b in set(best.tolist()))
    return {"qe": E.min(1).mean(), "te": float((abs(row[best] - row[second]) + abs(col[best] - col[second]) != 1).mean()), "nodes_used": len(set(best.tolist())), "purity": most / 90}, {
        "dtw_weights": W.transpose(2, 1, 0), "dtw_nodes": best.astype(np.int16), "dtw_distances": E.min(1)}


def hexsom():
    X = np.array([[float(v) for v in r] for r in lines("states.csv")])
    X = (X - X.mean(0)) / X.std(0)
    W = X[[int(r[0]) for r in lines("start_nodes.csv")]]
    row, col = np.divmod(np.arange(120), 12)
    place = col + row % 2 / 2 + 1j * row * np.sqrt(3) / 2
    far = np.min([abs(place[:, None] - place + a * 12 + 1j * b * 5 * np.sqrt(3)) for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
    near = []
    for r, c in zip(row, col):
        side = c if r % 2 else c - 1                           # the two nodes above and below: odd rows are shifted to the right
        near.append(sorted(int(rr % 10 * 12 + cc % 12) for rr, cc in ((r, c - 1), (r, c + 1), (r - 1, side), (r - 1, side + 1), (r + 1, side), (r + 1, side + 1))))
    assert all(np.allclose(far[k][near[k]], 1) and (abs(far[k] - 1) < 1e-9).sum() == 6 for k in range(120))
    for t in range(60):
        best = ((X[:, None] - W) ** 2).sum(2).argmin(1)
        h = np.exp(-far[:, best] ** 2 / (2 * (4 * (0.5 / 4) ** (t / 59)) ** 2))
        W = h @ X / h.sum(1, keepdims=True)
    E = np.sqrt(((X[:, None] - W) ** 2).sum(2))
    best, second = np.argsort(E, 1, kind="stable")[:, :2].T
    groups, cost = [{k} for k in range(120)], 0.0
    while len(groups) > 6:
        middle, best_pair = [W[sorted(g)].mean(0) for g in groups], (np.inf, 0, 0)
        for a in range(len(groups)):
            around = {m for k in groups[a] for m in near[k]}
            for b in range(a + 1, len(groups)):
                if around & groups[b]:
                    na, nb = len(groups[a]), len(groups[b])
                    best_pair = min(best_pair, (na * nb / (na + nb) * ((middle[a] - middle[b]) ** 2).sum(), a, b))
        cost, a, b = best_pair
        groups[a] |= groups.pop(b)
    groups.sort(key=min)
    name = np.array([next(i for i, g in enumerate(groups) if k in g) for k in range(120)])
    U = np.array([np.mean([np.linalg.norm(W[k] - W[m]) for m in near[k]]) for k in range(120)])
    return {"qe": E.min(1).mean(), "te": float(np.mean([s not in near[b] for b, s in zip(best, second)])), "nodes_used": len(set(best.tolist())), "last_cost": float(cost)}, {
        "hex_weights": W, "hex_nodes": best.astype(np.int16), "hex_u": U, "hex_groups": name.astype(np.int16)}


TASKS = [deepzoom, buddhabrot, islands, centres, doubling, recurrence, dtwsom, hexsom]


def main():
    chosen = [f for f in TASKS if f.__name__ in sys.argv] or TASKS
    numbers, arrays, known, there = {}, {}, {}, {}
    if os.path.exists(os.path.join(HERE, "answers.json")):
        with open(os.path.join(HERE, "answers.json"), encoding="utf-8") as f, np.load(os.path.join(HERE, "answers.npz")) as g:
            known, there = json.load(f), dict(g)
    for f in chosen:
        t = time.time()
        n, a = f()
        numbers[f.__name__], arrays = json.loads(json.dumps(n, default=float)), {**arrays, **a}
        print(f"{f.__name__}, {time.time() - t:.0f} s: {str(n)[:300]}", flush=True)
    if "--save" in sys.argv:
        with open(os.path.join(HERE, "answers.json"), "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({t.__name__: {**known, **numbers}.get(t.__name__) for t in TASKS}, indent=1) + "\n")
        return np.savez_compressed(os.path.join(HERE, "answers.npz"), **{**there, **arrays})

    def same(a, b):
        return a == b or (isinstance(a, float) and abs(a - b) <= 1e-9 * abs(b)) or (isinstance(a, list) and len(a) == len(b) and all(map(same, a, b)))
    bad = [t for t in numbers if not all(same(numbers[t][k], known[t][k]) for k in known[t])] + [k for k, v in arrays.items() if not np.allclose(v, there[k], rtol=1e-9, atol=1e-9)]
    print(f"DIFFERENT: {', '.join(bad)}" if bad else "\nAll the same as in answers.json and answers.npz.")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
