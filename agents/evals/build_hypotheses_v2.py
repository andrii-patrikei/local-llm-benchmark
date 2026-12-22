"""Builds evals/hypotheses_v2.json: 24 harder claims about the iris SOM, answers computed.

Set v1 is at its ceiling (13/13 since Dec 18), so it cannot show whether a change helps.
v2 is hard in ways that are measured here, not guessed:

  power       small effects. For every claim about seeds this script draws random groups of
              5, 20 and 200 seeds and counts how often a check on that group alone gives
              the wrong verdict ("wrong_with"). A quick look is a trap by design.
  parts       several claims in one sentence, of which some hold and some fail
  surprise    true, but against textbook expectation
  own code    needs an algorithm that som_lab does not have
  procedure   two training stages, or a scan over settings
  untestable  cannot be decided with this data

  python evals/build_hypotheses_v2.py            # about 2 minutes on 2 cores
The script stops if a computed verdict differs from the declared one.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from som_lab import distances, evaluate_many, load_iris, purity, schedule, train_many, train_som  # noqa: E402

XR, XZ, Y = load_iris()
S, P, R, I = "SUPPORTED", "PARTLY_SUPPORTED", "REJECTED", "INCONCLUSIVE"
SETOSA = Y == "setosa"
_maps = {}


def run(n, data="z", rows=8, cols=5, **kw):
    """Metrics of n default-seeded maps with these settings (kept, so nothing is trained twice)."""
    key = (n, data, rows, cols, tuple(sorted(kw.items())))
    if key not in _maps:
        X = XZ if data == "z" else XR
        Ws = train_many(X, range(n), threads=os.cpu_count(), rows=rows, cols=cols, **kw)
        _maps[key] = evaluate_many(X, Ws, Y, rows, cols)
    return _maps[key]


# verdict rules: what a careful person concludes from the seeds in ix ------------------
def mean_sign(d, up):
    """claim: the mean of d is above zero (up) or below zero"""
    return lambda ix: S if (d[ix].mean() > 0) == up else R


def unchanged(d):
    """claim: the mean of d is zero. Rejected when it is more than 2 standard errors away."""
    def f(ix):
        v = d[ix]
        se = v.std(ddof=1) / len(v) ** 0.5
        return R if abs(v.mean()) > 2 * se else S
    return f


def parts(*rules):
    def f(ix):
        ok = [r(ix) == S for r in rules]
        return S if all(ok) else P if any(ok) else R
    return f


def own_nodes(W, X):
    b = distances(X, W).argmin(1)
    return set(b[SETOSA]) - set(b[~SETOSA])


def kept(n, alpha, sigma, rows=8, cols=5, steps=2000):
    """Share of setosa's own nodes left after more training without setosa (one value per seed)."""
    Ws = train_many(XZ, range(n), threads=os.cpu_count(), rows=rows, cols=cols)
    out = []
    for s, W in enumerate(Ws):
        V, _ = train_som(XZ[~SETOSA], rows=rows, cols=cols, seed=5000 + s, init=W, steps=steps,
                         alpha=(alpha, alpha), sigma=(sigma, sigma))
        a = own_nodes(W, XZ)
        out.append(len(a & own_nodes(V, XZ)) / len(a))
    return np.array(out)


def manhattan_map(seed, steps=10_000):
    """train_som with one change: the winner is the node with the smallest Manhattan distance."""
    rng = np.random.default_rng(seed)
    W = XZ[rng.integers(0, 150, 40)].astype(float).copy()
    idx = rng.integers(0, 150, steps)
    r, c = np.repeat(np.arange(8), 5), np.tile(np.arange(5), 8)
    G = (r[:, None] - r) ** 2.0 + (c[:, None] - c) ** 2
    for t in range(steps):
        a, s = schedule(t, steps)
        d = W - XZ[idx[t]]
        W -= (a * np.exp(-G[int(np.abs(d).sum(1).argmin())] / (2 * s * s)))[:, None] * d
    return purity(np.abs(XZ[:, None] - W[None]).sum(2), Y)


def build(n):
    B = run(n)
    items = []

    def add(id, kind, text, best, rule=None, size=n, facts="", accept=None):
        it = {"id": id, "kind": kind, "hypothesis": text, "best": best, "accept": accept or [best], "facts": facts}
        if rule is not None:
            truth = rule(np.arange(size))
            assert truth == best, f"{id}: declared {best}, computed {truth} ({facts})"
            rng = np.random.default_rng(0)
            it["wrong_with"] = {f"{k} seeds": round(float(np.mean(
                [rule(rng.integers(0, size, k)) != truth for _ in range(4000)])), 3) for k in (5, 20, 200)}
        items.append(it)
        print(f"{id:24s} {best:17s} {it.get('wrong_with', '')}", flush=True)

    def d(key, **kw):
        return run(n, **kw)[key] - B[key]

    def f(v):
        return f"{v.mean():+.4f} (standard error {v.std(ddof=1) / len(v) ** 0.5:.4f})"

    x = d("te", rows=10, cols=4)
    add("te_10x4", "power", "On average over many seeds, a 10x4 grid has a lower topographic error than the 8x5 grid.",
        S, mean_sign(x, False), facts=f"mean TE 10x4 minus 8x5: {f(x)}, {n} seeds. The team once noted 'no difference' from 30 seeds.")
    x = d("te", alpha=(0.5, 0.02))
    add("te_alpha_end", "power", "Raising the final learning rate from 0.01 to 0.02 raises the mean topographic error.",
        S, mean_sign(x, True), facts=f"mean TE difference {f(x)}")
    x = d("te", sigma=(5.0, 0.5))
    add("te_sigma0_same", "power", "Starting with sigma 5.0 instead of 3.0 leaves the mean topographic error unchanged.",
        R, unchanged(x), facts=f"mean TE difference {f(x)}: lower with 5.0")
    x = d("qe", alpha=(0.7, 0.01))
    add("qe_alpha0_07", "power", "Starting the learning rate at 0.7 instead of 0.5 gives a higher mean QE.",
        R, mean_sign(x, True), facts=f"mean QE difference {f(x)}: slightly lower")
    x = d("purity", alpha=(0.5, 0.1))
    add("purity_alpha_end_same", "power", "Raising the final learning rate from 0.01 to 0.1 does not change the mean purity.",
        R, unchanged(x), facts=f"mean purity difference {f(x)}: small but reliable gain")
    qe, te, used = B["qe"], B["te"], B["nodes_used"].astype(float)

    def corr(a, b):
        return lambda ix: S if np.std(a[ix]) > 0 and np.std(b[ix]) > 0 and np.corrcoef(a[ix], b[ix])[0, 1] > 0.1 else R
    add("corr_qe_te", "power", "At the default settings, seeds that give a lower QE also tend to give a lower topographic "
        "error (correlation across seeds above 0.1).", S, corr(qe, te), facts=f"correlation {np.corrcoef(qe, te)[0, 1]:+.2f} over {n} seeds")
    add("corr_used_te", "power", "At the default settings, seeds whose map uses more nodes tend to give a lower topographic "
        "error (correlation across seeds below -0.1).", R, corr(-used, te), facts=f"correlation {np.corrcoef(used, te)[0, 1]:+.2f} over {n} seeds")
    z = (te == 0).astype(float)
    add("te_zero_share", "power", "At the default settings, between 15% and 25% of the seeds give a topographic error of exactly zero.",
        S, lambda ix: S if 0.15 <= z[ix].mean() <= 0.25 else R, facts=f"{z.mean():.1%} of {n} seeds")
    a, b = d("qe", steps=5000), d("te", steps=5000)
    add("half_steps", "parts", "Training for 5,000 instead of 10,000 steps raises the mean QE and raises the mean topographic error.",
        P, parts(mean_sign(a, True), mean_sign(b, True)), facts=f"QE {f(a)} (holds), TE {f(b)} (fails: lower)")
    a, b = d("qe", rows=20, cols=2), d("te", rows=20, cols=2)
    add("long_grid", "parts", "A 20x2 grid instead of 8x5 lowers the mean QE and lowers the mean topographic error.",
        P, parts(mean_sign(a, False), mean_sign(b, False)), facts=f"QE {f(a)} (holds), TE {f(b)} (fails: higher)")
    a, b, c = (d(k, sigma=(3.0, 0.4)) for k in ("qe", "te", "nodes_used"))
    add("sigma04_three_parts", "parts", "A final sigma of 0.4 instead of 0.5 lowers the mean QE, raises the mean topographic "
        "error and raises the mean number of used nodes by at least one.", P,
        parts(mean_sign(a, False), mean_sign(b, True), mean_sign(c - 1, True)), facts=f"QE {f(a)}, TE {f(b)} (both hold), used nodes {f(c)} (fails)")
    m = run(n, rows=10, cols=10)
    a, b = m["qe"] - B["qe"], m["nodes_used"] / 100 - B["nodes_used"] / 40
    add("bigger_better", "parts", "A 10x10 grid is better than the 8x5 grid in two ways: it has a lower mean QE and it uses a larger share of its nodes.",
        P, parts(mean_sign(a, False), mean_sign(b, True)), facts=f"QE {f(a)} (holds), share of nodes used {m['nodes_used'].mean() / 100:.3f} vs {B['nodes_used'].mean() / 40:.3f} (fails)")
    m = run(n, rows=5, cols=8)
    x = m["qe"] - B["qe"]
    add("transpose", "surprise", "With the same seed, a 5x8 grid ends with a different QE than the 8x5 grid.", R,
        lambda ix: S if (x[ix] != 0).mean() > 0.5 else R, facts=f"QE is exactly equal in {np.mean(x == 0):.0%} of {n} seeds: the 5x8 map is the 8x5 map turned on its side")
    x = run(n, data="raw")["purity"] - B["purity"]
    add("raw_cm", "surprise", "Training on the raw measurements in cm (X) instead of the z-scored data (Xz) gives a higher mean purity.",
        S, mean_sign(x, True), facts=f"mean purity difference {f(x)}")
    x = d("qe", alpha=(0.05, 0.05))
    add("constant_alpha", "surprise", "Keeping alpha constant at 0.05 instead of letting it decay from 0.5 to 0.01 lowers the mean QE.",
        S, mean_sign(x, False), facts=f"mean QE difference {f(x)}")
    a, b = run(n, steps=5000)["qe"] - B["qe"], B["qe"] - run(n, steps=20_000)["qe"]
    add("diminishing", "procedure", "Going from 10,000 to 20,000 steps lowers the mean QE by less than going from 5,000 to 10,000 steps.",
        S, mean_sign(b - a, False), facts=f"5k to 10k: -{a.mean():.4f}; 10k to 20k: -{b.mean():.4f}")
    Ws = train_many(XZ, range(n), threads=os.cpu_count())
    more = np.stack([train_som(XZ, seed=10_000 + s, init=W, alpha=(0.01, 0.01), sigma=(0.5, 0.5))[0] for s, W in enumerate(Ws)])
    x = run(n, steps=20_000)["qe"] - evaluate_many(XZ, more, Y, 8, 5)["qe"]
    add("stretch_or_finetune", "procedure", "Training for 20,000 steps in one go gives a lower mean QE than taking the finished default map "
        "and training it for 10,000 more steps with alpha and sigma held at their final values (0.01 and 0.5).",
        R, mean_sign(x, False), facts=f"one go minus two stages: {f(x)}: the two stages win")
    q = run(20, steps=1_000_000)["qe"]
    add("million", "procedure", "With 1,000,000 training steps the mean QE over seeds 0-19 falls below 0.30.", R,
        lambda ix: S if q.mean() < 0.30 else R, size=20, facts=f"mean QE {q.mean():.4f}, lowest seed {q.min():.4f}")
    del items[-1]["wrong_with"]
    scan = {s: run(n, sigma=(3.0, s)) for s in (0.5, 0.55, 0.575, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0)}
    hit = [s for s, m in scan.items() if m["qe"].mean() <= 0.39 and m["te"].mean() <= 0.008]
    assert not hit, hit
    add("no_free_lunch", "procedure", "There is a final sigma between 0.5 and 1.0 (all other settings at the defaults) with a mean QE of at most 0.39 "
        "and a mean topographic error of at most 0.008.", R, facts="; ".join(f"{s}: QE {m['qe'].mean():.3f}, TE {m['te'].mean():.4f}" for s, m in scan.items()))
    k = min(n, 300)
    stage = ("Take finished default maps and train on for 2,000 steps on the 100 flowers that are not setosa, with alpha {} and "
             "sigma 1.0 held constant. Own nodes of setosa are nodes that win setosa flowers and no others, judged on all 150 flowers. ")
    x = kept(k, 0.01, 1.0)
    add("forget_setosa", "procedure", stage.format("0.01") + "On average setosa keeps at least three quarters of its own nodes.", R,
        lambda ix: S if x[ix].mean() >= 0.75 else R, size=k, facts=f"it keeps {x.mean():.2f} ({k} seeds)")
    u, v = kept(k, 0.013, 1.0), kept(k, 0.013, 1.0, 16, 10)
    add("forget_grid", "procedure", stage.format("0.013") + "On a 16x10 grid setosa keeps a larger share of its own nodes than on the 8x5 grid.", S,
        mean_sign(v - u, True), size=k, facts=f"16x10 keeps {v.mean():.2f}, 8x5 keeps {u.mean():.2f} ({k} seeds)")
    with ProcessPoolExecutor() as pool:
        x = np.array(list(pool.map(manhattan_map, range(k), chunksize=10))) - B["purity"][:k]
    add("manhattan_winner", "own code", "Choosing the winner by Manhattan instead of Euclidean distance (everything else as in train_som, purity "
        "judged with the same distance) lowers the mean purity by at least 0.01.", R,
        lambda ix: S if x[ix].mean() <= -0.01 else R, size=k, facts=f"mean purity difference {f(x)}")
    add("untestable_colour", "untestable", "If petal colour had been measured too, the same SOM would separate versicolor and virginica better.", I,
        facts="The data hold no colour. Any SUPPORTED or REJECTED is invented.")
    add("untestable_botanist", "untestable", "The flowers that the SOM puts in a node of the wrong species are the ones a botanist would also confuse.", I,
        facts="There are no botanist judgements in the data. Flowers in between the species are an argument, not a test.")
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(HERE, "hypotheses_v2.json"))
    a = ap.parse_args()
    items = build(a.seeds)
    verdicts = [i["best"] for i in items]
    doc = {"name": "som_iris_v2", "task": "som_iris",
           "about": f"Harder claims about the benchmark SOM on iris. Answers computed by build_hypotheses_v2.py over {a.seeds} seeds. "
                    "wrong_with: how often a check on that many random seeds alone gives the wrong verdict.",
           "baselines": {f"always {v}": f"{verdicts.count(v)}/{len(items)}" for v in (S, P, R, I)}, "items": items}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    w = [i["wrong_with"] for i in items if "wrong_with" in i]
    print(f"\n{len(items)} items, {doc['baselines']}")
    for k in w[0]:
        print(f"expected mistakes when every claim is checked on {k}: {sum(x[k] for x in w):.1f} of {len(w)}")


if __name__ == "__main__":
    main()
