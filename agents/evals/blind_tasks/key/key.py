"""The right answers of the 12 tasks, first way (Python). The second way is key.cpp. python key.py prints them as JSON."""
import datetime
import json
from collections import Counter, deque


def rnd(seed):
    x = seed
    while True:
        x = (x * 1103515245 + 12345) % 2147483648
        yield x // 65536


def lakes():
    R, H, W = rnd(11), 240, 360
    land = [[next(R) % 100 < 58 for _ in range(W)] for _ in range(H)]
    seen, isl, lak = set(), [], []
    for a in range(H):
        for b in range(W):
            if (a, b) in seen:
                continue
            kind, q, cells = land[a][b], deque([(a, b)]), []
            seen.add((a, b))
            while q:
                i, j = q.popleft()
                cells.append((i, j))
                for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)) + (() if kind else ((1, 1), (1, -1), (-1, 1), (-1, -1))):
                    p = (i + di, (j + dj) % W)
                    if 0 <= p[0] < H and p not in seen and land[p[0]][p[1]] == kind:
                        seen.add(p)
                        q.append(p)
            if kind:
                isl.append(len(cells))
            elif all(0 < i < H - 1 for i, _ in cells):
                lak.append(len(cells))
    return dict(islands=len(isl), largest=max(isl), lakes=len(lak), lake_cells=sum(lak))


def cells():
    R, n = rnd(12), 60
    age = {}
    for i in range(n):
        for j in range(n):
            if next(R) % 10 < 4:
                age[i, j] = 1
    births, most = 0, len(age)
    for _ in range(100):
        near = Counter((i + a, j + b) for i, j in age for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
        new = {}
        for p in set(near) | set(age):
            if not (0 <= p[0] < n and 0 <= p[1] < n):
                continue
            if p in age:
                if age[p] < 5 and near[p] in (2, 3):
                    new[p] = age[p] + 1
            elif near[p] in (3, 6):
                new[p] = 1
                births += 1
        age = new
        most = max(most, len(age))
    return dict(alive=len(age), age_sum=sum(age.values()), births=births, most=most)


def bank():
    R, t = rnd(13), 0
    free, done, busy = [0] * 3, [0] * 3, [0] * 3
    served = wait = end = 0
    for _ in range(2000):
        t += next(R) % 5
        need = 3 + next(R) % 12
        begin = max(t, min(free))
        if begin - t > 12:
            continue
        c = next(k for k in range(3) if free[k] <= begin)
        served, wait, end = served + 1, wait + begin - t, max(end, begin + need)
        busy[c] += need
        done[c] += 1
        free[c] = begin + need + (2 if done[c] % 4 == 0 else 0)
    return dict(served=served, wait_sum=wait, busy_2=busy[1], end=end)


def calendar():
    D = datetime.date
    months = [(y, m) for y in range(1900, 2400) for m in range(1, 13)]
    f = [D(y, m, 13) for y, m in months if D(y, m, 13).weekday() == 4]
    before = {1, 2, 4, 6, 8, 9, 11}
    five = sum(sum((D(y, m, 1) + datetime.timedelta(k)).month == m and (D(y, m, 1) + datetime.timedelta(k)).weekday() == 6 for k in range(31)) == 5 for y, m in months)
    return dict(friday_13=sum(d.month in before for d in f), five_sundays=five, week_53=sum(D(y, 12, 28).isocalendar()[1] == 53 for y in range(1900, 2400)),
                longest_gap=max((b - a).days for a, b in zip(f, f[1:])))


def meetings():
    R, use = rnd(15), Counter()
    for _ in range(400):
        a = next(R) % 5000
        use.update(range(a, a + 1 + next(R) % 40))
    m = sorted(use)
    gaps = [b - a - 1 for a, b in zip(m, m[1:])]
    top = max(use.values())
    return dict(covered=len(m), exactly_two=sum(v == 2 for v in use.values()), blocks=1 + sum(g >= 3 for g in gaps), longest_free=max(gaps), most=top, last_most=max(k for k in m if use[k] == top))


def league():
    R = rnd(16)
    P, S, G = Counter(), Counter(), Counter()
    for a in range(1, 21):
        for b in range(a + 1, 21):
            x, y = next(R) % 5, next(R) % 5
            S[a] += x; G[a] += y; S[b] += y; G[b] += x
            if x == y:
                p = 2 if x >= 3 else 1
                P[a] += p; P[b] += p
            else:
                w, l = (a, b) if x > y else (b, a)
                d = abs(x - y)
                P[w] += 4 if d >= 3 else 3
                P[l] += 1 if d == 1 else 0
    order = sorted(range(1, 21), key=lambda t: (-P[t], G[t] - S[t], G[t], -t))
    n = Counter(P[t] for t in order)
    return dict(winner=order[0], winner_points=P[order[0]], last=order[-1], points=sum(P.values()), same_points=sum(n[P[t]] > 1 for t in order), check=sum(k * t for k, t in enumerate(order, 1)))


def letters():
    R = rnd(17)
    w = "".join("abc"[next(R) % 3] for _ in range(3000))
    places, diff = 0, set()
    for c in range(3000):
        k = 1
        while c - k >= 0 and c + k < 3000 and w[c - k] == w[c + k]:
            places += 1
            diff.add(w[c - k:c + k + 1])
            k += 1
    import itertools
    return dict(places=places, different=len(diff), runs_3=sum(len(list(g)) == 3 for _, g in itertools.groupby(w)), aba=w.count("aba"), longest=max(map(len, diff)))


def recurrence():
    R = rnd(18)
    s = [next(R) % 50 for _ in range(400)]
    n = 397
    rec = {(i, j) for i in range(n) for j in range(n) if abs(i - j) > 2 and abs(s[i] - s[j]) <= 6 and abs(s[i + 3] - s[j + 3]) <= 6}
    L = []
    for i, j in rec:
        if (i - 1, j - 1) not in rec:
            k = 1
            while (i + k, j + k) in rec:
                k += 1
            L.append(k)
    return dict(points=len(rec), lines=sum(k >= 2 for k in L), line_points=sum(k for k in L if k >= 2), longest=max(L), column=max(Counter(i for i, _ in rec).values()))


def robot():
    n, colour, stood = 50, Counter(), Counter({(0, 0): 1})
    i = j = d = 0                                                          # 0 up, 1 right, 2 down, 3 left
    for _ in range(20000):
        c = colour[i, j]
        d = (d + (1, 3, 0)[c]) % 4
        colour[i, j] = (c + 1) % 3
        i, j = (i + (-1, 0, 1, 0)[d]) % n, (j + (0, 1, 0, -1)[d]) % n
        stood[i, j] += 1
    return dict(row=i, column=j, colour_1=sum(v == 1 for v in colour.values()), visited=len(stood), most=max(stood.values()))


def stock():
    R, q = rnd(20), deque()                                                # one entry for every piece
    paid = cost = damage = missing = 0
    for _ in range(1500):
        kind, amount, price = next(R) % 10, 1 + next(R) % 20, 100 + next(R) % 400
        take = min(amount, len(q))
        if kind < 5:
            q.extend([price] * amount)
        elif kind < 9:
            cost += sum(q.popleft() for _ in range(take))
            paid += take * price * 95 // 100 if take >= 10 else take * price
            missing += amount - take
        else:
            damage += sum(q.pop() for _ in range(take))
    return dict(profit=paid - cost, damage=damage, left=len(q), value=sum(q), missing=missing)


def chains():
    N = 100000
    f, top = [0] * (N + 1), (1, 1)
    for n in range(1, N + 1):
        m, k, hi = n, 0, n
        while m != 1:
            if m % 2:
                k, m = k + 1, 3 * m + 1
            else:
                m //= 2
            hi = max(hi, m)
        f[n] = k
        if hi > top[0]:
            top = (hi, n)
    b = max(f)
    return dict(best_count=b, best=max(n for n in range(1, N + 1) if f[n] == b), twins=sum(f[n] == f[n + 1] for n in range(1, N)), total=sum(f), top=top[0], top_n=top[1])


def filter_():
    R, n = rnd(22), 5000
    v = [next(R) % 200 + (1000 if i % 97 == 0 else 0) for i in range(n)]
    c, rep = v[:5], 0
    for i in range(5, n):
        m = sorted(c[-5:])[2]
        bad = abs(v[i] - m) > 80
        rep += bad
        c.append(m if bad else v[i])
    y = [sum(p := c[max(0, i - 2):i + 3]) // len(p) for i in range(n)]
    top = max(y[10:])
    return dict(replaced=rep, clean_sum=sum(c), smooth_sum=sum(y), peaks=sum(y[i] > y[i - 1] and y[i] >= y[i + 1] for i in range(1, n - 1)), largest=top, where=max(i for i in range(10, n) if y[i] == top))


ALL = dict(lakes=lakes, cells=cells, bank=bank, calendar=calendar, meetings=meetings, league=league, letters=letters, recurrence=recurrence, robot=robot, stock=stock, chains=chains, filter=filter_)
if __name__ == "__main__":
    print(json.dumps({k: f() for k, f in ALL.items()}, indent=1))
