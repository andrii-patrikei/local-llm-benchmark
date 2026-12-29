"""Is the pairs map more than a known method? Against RCA (2002, 2005) and against neural networks that also learn without task names.

Only the 54 children for development, 9 parts, the same recordings, the same 25 nodes, the same 7 groups and fixed starts for all. The file
runs/movement_raw.csv holds nobody else, so the 27 locked children cannot be read here.

  pairs map      as in experiments/locked_pairs_map/run.py, nothing changed
  RCA            relevant component analysis (Shental 2002, Bar-Hillel 2005): distances in units of the scatter inside a recording. It is
                 the pairs map without its person part and without its loop
  networks       learn that two moments of one recording belong together (contrastive learning, like SimCLR and CPC). Four of them:
                 waves or spectra as input, and the wrong answers from everybody or only from the same child (that uses who is who)
Every opponent gets a map and two ways to cut it: by distance, and with the borders from walks, which belong to the pairs map.

Fixed on Dec 28, 2026, before the first run:
  Main number: right task by group. For each family (RCA, networks) the BEST variant counts, picked afterwards with the task names. The networks
  also get their best number of steps (300, 1000 or 3000), and count as the average of 3 starts. That helps the opponents on purpose.
  survives       more children are better than worse against the best of BOTH families, sign test over the 54 children, two-sided, p < 0.05
  does not       everything else. Then there is no methods paper in the pairs map as it is
Known before: on these children RCA with the borders from walks has 90.0% by group, the pairs map 93.5%. Not known: the test over the children, and
all numbers of the networks.
  Surviving proves little: the settings of the pairs map were chosen on these children, those of the networks were not chosen at all. The next
  step would be the four data sets that chose nothing. Losing counts, because the test leans to the pairs map there.

  python experiments/old_and_neural/run.py                    # needs runs/movement_raw.csv (tools/movement_raw.py) and PyTorch
  python experiments/old_and_neural/run.py --only-rca         # without the networks, a few minutes, no graphics card
"""
import argparse
import csv
import importlib.util
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(os.path.dirname(HERE))
spec = importlib.util.spec_from_file_location("locked_pairs_map", os.path.join(AGENTS, "experiments", "locked_pairs_map", "run.py"))
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)

STEPS, STARTS, NETS = (300, 1000, 3000), 3, [(i, w) for i in ("waves", "spectra") for w in ("everybody", "same child")]
CUTS = ("distance", "walks")
KEY = {"pairs map": (414, 404), "usual map, distance": (363, 260)}


def load(raw):
    """Signals of each recording, its child and its task, in the order of the file."""
    parts = {}
    with open(raw, encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        if next(rows) != ["child", "activity", "ax", "ay", "az", "gx", "gy", "gz"]:
            raise SystemExit("This is not the file of tools/movement_raw.py.")
        for r in rows:
            parts.setdefault((r[0], int(r[1])), []).append([float(v) for v in r[2:]])
    kids = sorted({k[0] for k in parts})
    return [np.array(v) for v in parts.values()], np.array([kids.index(k[0]) for k in parts]), np.array([2 if k[1] == 8 else k[1] for k in parts])


def spectra(w):
    """Windows (n, 400, 6) to 243 numbers each, as in the pairs map."""
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    p = np.abs(np.fft.rfft((w - w.mean(1, keepdims=True)) * hann[:, None], axis=1)[:, 1:41]) ** 2 / (100 * (hann ** 2).sum())
    return np.concatenate([np.log10(p + 1e-6).transpose(0, 2, 1).reshape(len(w), -1), w.mean(1)[:, :3]], 1)


def looks(signals):
    w = [x[s:s + 400] for x in signals for s in range(0, len(x) - 399, 200)]
    return np.array(w), np.array([i for i, x in enumerate(signals) for _ in range(0, len(x) - 399, 200)])


def means(L, rec):
    return np.array([L[rec == i].mean(0) for i in range(rec.max() + 1)])


def one_child(a, b, y, yt, child):
    """Right answers if only one child tells its task names, average over all children who could do it."""
    return np.mean([pm.right(a[child == k], b, y[child == k], yt) for k in np.unique(child)], 0)


def score(A, L, rec, B, y, yt, child, cuts=CUTS):
    """Map and cuts for any numbers. {cut: (by node, by group, by group with the names of one child)} for each test recording."""
    W = pm.train(A)
    a, b, out = pm.near(A, W), pm.near(B, W), {}
    for c in cuts:
        g = pm.cut_distance(W) if c == "distance" else pm.cut_walks(W, a, pm.near(L, W), rec, len(A))
        out[c] = (pm.right(a, b, y, yt), pm.right(g[a], g[b], y, yt), one_child(g[a], g[b], y, yt, child))
    return out


def rca(A, L, rec):
    """Whitening by the scatter inside the recordings, with the same little softness as the pairs map."""
    E = L - A[rec]
    C = E.T @ E / (len(L) - len(A))
    return np.linalg.cholesky(np.linalg.inv(C + 0.03 * np.trace(C) / len(C) * np.eye(len(C))))


def network(kind, wrong, train_x, child, windows, start, steps=STEPS):
    """Learns from the signals of the training children. {steps: numbers for every window}, length 1 each."""
    import torch
    from torch import nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(start)
    rng = np.random.default_rng(start)
    n, everything = len(train_x), np.concatenate(train_x)
    mu, sd = everything.mean(0), everything.std(0)
    long = torch.tensor(np.concatenate([(x - mu) / sd for x in train_x]), dtype=torch.float32, device=dev)
    begin, room = np.cumsum([0] + [len(x) for x in train_x[:-1]]), np.array([len(x) - 399 for x in train_x])
    hann = torch.hann_window(400, periodic=True, device=dev)
    tmu, tsd = (torch.tensor(v, dtype=torch.float32, device=dev) for v in (mu, sd))

    def spec_of(w):
        w = w * tsd + tmu
        p = torch.fft.rfft((w - w.mean(1, keepdim=True)) * hann[:, None], dim=1)[:, 1:41].abs() ** 2 / (100 * (hann ** 2).sum())
        return torch.cat([torch.log10(p + 1e-6).transpose(1, 2).flatten(1), w.mean(1)[:, :3]], 1)

    def take(at):
        return long[torch.as_tensor(at, device=dev)[:, None] + torch.arange(400, device=dev)]
    if kind == "waves":
        def block(i, o, k, s):
            return [nn.Conv1d(i, o, k, s, k // 2), nn.BatchNorm1d(o), nn.ReLU()]
        body = nn.Sequential(*block(6, 64, 9, 2), *block(64, 128, 7, 2), *block(128, 128, 5, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten())

        def enter(w):
            return w.transpose(1, 2)
    else:
        sample = spec_of(take(np.repeat(begin, 8) + rng.integers(0, np.repeat(room, 8))))
        smu, ssd = sample.mean(0), sample.std(0) + 1e-6
        body = nn.Sequential(nn.Linear(243, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU())

        def enter(w):
            return (spec_of(w) - smu) / ssd
    head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64))
    body, head = body.to(dev), head.to(dev)
    opt = torch.optim.AdamW([*body.parameters(), *head.parameters()], 1e-3, weight_decay=1e-4)
    who = torch.as_tensor(np.tile(child, 2), device=dev)
    allowed = ~torch.eye(2 * n, dtype=torch.bool, device=dev)
    if wrong == "same child":
        allowed &= who[:, None] == who[None]
    target = torch.arange(2 * n, device=dev).roll(n)
    ready = torch.tensor((windows - mu) / sd, dtype=torch.float32, device=dev)
    out = {}
    for t in range(1, max(steps) + 1):
        body.train()
        at = np.concatenate([begin + rng.integers(0, room) for _ in (0, 1)])
        w = take(at)
        w = w * (1 + 0.1 * torch.randn(len(w), 1, 6, device=dev)) + 0.05 * torch.randn_like(w)
        z = nn.functional.normalize(head(body(enter(w))), dim=1)
        loss = nn.functional.cross_entropy((z @ z.T / 0.2).masked_fill(~allowed, -1e9), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t in steps:
            body.eval()
            with torch.no_grad():
                out[t] = np.concatenate([nn.functional.normalize(body(enter(p)), dim=1).cpu().numpy() for p in ready.split(2048)]).astype(float)
    return out


def run(signals, child, y, nets=True, parts=9, starts=STARTS, steps=STEPS):
    """{method: (by node, by group, names of one child)}, each a number for every recording: share of the starts in which it was right."""
    total = {}

    def put(name, where, res, share=1.0):
        for i, r in enumerate(res):
            total.setdefault(name, np.zeros((3, len(y))))[i][where] += share * r
    windows, rec = looks(signals)
    Q = spectra(windows)
    for f in range(parts):
        began, test = time.time(), child % parts == f
        tr, te = np.flatnonzero(~test), np.flatnonzero(test)
        in_tr = ~test[rec]
        r_tr, r_te = np.searchsorted(tr, rec[in_tr]), np.searchsorted(te, rec[~in_tr])
        c, yy, yt = child[tr], y[tr], y[te]
        A, B = means(Q[in_tr], r_tr), means(Q[~in_tr], r_te)
        mu, sd = A.mean(0), A.std(0, ddof=1)
        A, L, B = (A - mu) / sd, (Q[in_tr] - mu) / sd, (B - mu) / sd
        put("usual map, distance", te, score(A, L, r_tr, B, yy, yt, c, ("distance",))["distance"])
        R, W, a, g = pm.pairs_map(A, L, r_tr, c)
        b = pm.near(B @ R, W)
        put("pairs map", te, (pm.right(a, b, yy, yt), pm.right(g[a], g[b], yy, yt), one_child(g[a], g[b], yy, yt, c)))
        R = rca(A, L, r_tr)
        for cut, res in score(A @ R, L @ R, r_tr, B @ R, yy, yt, c).items():
            put(f"RCA, {cut}", te, res)
        for kind, wrong in NETS if nets else []:
            for s in range(starts):
                for t, Z in network(kind, wrong, [signals[i] for i in tr], c, windows, 100 * f + s, steps).items():
                    for cut, res in score(means(Z[in_tr], r_tr), Z[in_tr], r_tr, means(Z[~in_tr], r_te), yy, yt, c).items():
                        put(f"network, {kind}, {wrong}, {t} steps, {cut}", te, res, 1 / starts)
        print(f"part {f + 1} of {parts}, {(time.time() - began) / 60:.1f} minutes", flush=True)
    return total


def best(total, family):
    return max((m for m in total if m.startswith(family)), key=lambda m: total[m][1].sum())


def sign_test(a, b, child):
    """As in look 7, but shares of right answers from several starts are compared with a little room for rounding."""
    return pm.sign_test(np.round(a, 6), np.round(b, 6), child)


def report(total, child, families=("RCA", "network")):
    n, p100 = len(child), lambda v: f"{100 * v.mean():.1f}%"
    L = [f"{len(np.unique(child))} children, {n} recordings, every child tested once.", "", "| Method | By node | By group | By group, names from one child |", "|---|---|---|---|"]
    order = ["usual map, distance", *sorted((m for m in total if m.startswith(families)), key=lambda m: total[m][1].sum()), "pairs map"]
    L += [f"| {m} | {p100(total[m][0])} | {p100(total[m][1])} | {p100(total[m][2])} |" for m in order]
    L += ["", "| By group, pairs map against | Children better | Children worse | p |", "|---|---|---|---|"]
    passed = True
    for fam in families:
        m = best(total, fam)
        better, worse, p = sign_test(total["pairs map"][1], total[m][1], child)
        passed &= better > worse and p < 0.05
        L.append(f"| best of {fam}: {m} | {better} | {worse} | {p:.2g} |")
    verdict = "not decided, a family is missing" if len(families) < 2 else "survives" if passed else "does not survive"
    return "\n".join(L) + f"\n\nBy the rule: **{verdict}**\n", verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", nargs="?", default=os.path.join(AGENTS, "runs", "movement_raw.csv"))
    ap.add_argument("--only-rca", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(a.raw):
        raise SystemExit(f"{a.raw} is missing: python tools/movement_raw.py physical_exercise.csv")
    signals, child, y = load(a.raw)
    if (len(signals), len(np.unique(child))) != (432, 54):
        raise SystemExit("This should be 432 recordings of 54 children.")
    print("First without the networks: does the program give the known numbers?", flush=True)
    total = run(signals, child, y, False)
    got = {m: tuple(int(v.sum()) for v in total[m][:2]) for m in KEY}
    if got != KEY:
        raise SystemExit(f"The program is NOT right here: {got} instead of {KEY}. No result.")
    print("Yes.", flush=True)
    if not a.only_rca:
        import torch
        print("Now with them. PyTorch", torch.__version__, "on", torch.cuda.get_device_name() if torch.cuda.is_available() else "THE PROCESSOR, this will take many hours", flush=True)
        total = run(signals, child, y)
    text, verdict = report(total, child, ("RCA",) if a.only_rca else ("RCA", "network"))
    print("\n" + text)
    if a.only_rca:
        return
    with open(os.path.join(HERE, "result.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("# The pairs map against RCA and neural networks\n\nThe rule and every step: [run.py](run.py)\n\n" + text)
    with open(os.path.join(HERE, "result.json"), "w", encoding="utf-8", newline="\n") as f:
        per_child = {m: [[round(float(r[child == k].sum()), 3) for k in range(54)] for r in v] for m, v in total.items()}
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M"), "verdict": verdict, "right_of_8_per_child_by_node_group_and_one_child": per_child}, f)
    print("Save it: git add experiments/old_and_neural && git commit -m 'Pairs map against RCA and networks' && git push")


if __name__ == "__main__":
    main()
