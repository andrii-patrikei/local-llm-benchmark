import numpy as np
import som_lab

ROWS, COLS = 8, 5
SEEDS = (42, 7, 123)          # 3 separate seeds as the hypothesis requires

X, Xz, y = som_lab.load_iris()

def run(steps, seed):
    W, info = som_lab.train_som(Xz, rows=ROWS, cols=COLS, steps=steps,
                                alpha=(0.5, 0.01), sigma=(3.0, 0.5),
                                seed=seed, record_every=500)
    d2 = som_lab.distances(Xz, W)
    ev = som_lab.evaluate(Xz, W, y, ROWS, COLS)
    tr = info["qe_trace"]                       # list of (step, QE)
    return dict(qe=ev["qe"], te=ev["te"], used=ev["nodes_used"], pur=ev["purity"],
                trace=tr, qe0=info["qe0"] if "qe0" in info else None)

def tail_drop(res, steps, window=2000):
    """relative change of QE over the last `window` recorded steps (convergence probe)"""
    tgt = steps - window
    prev = [qe for (s, qe) in res["trace"] if s <= tgt]
    if not prev:
        return float("nan")
    return (res["qe"] - prev[-1]) / abs(prev[-1])

print("Baseline sanity (seed 42, 10k): QE=%.4f TE=%.4f nodes=%d purity=%.4f"
      % tuple(run(10000, 42)[k] for k in ("qe", "te", "used", "pur")))
print()

recs = []
for seed in SEEDS:
    r10 = run(10000, seed)
    r20 = run(20000, seed)
    r40 = run(40000, seed)     # diagnostic: is 20k enough to plateau?
    recs.append(dict(seed=seed, q10=r10["qe"], q20=r20["qe"], q40=r40["qe"],
                     d20_10=r20["qe"] - r10["qe"],
                     rel20_10=(r20["qe"] - r10["qe"]) / r10["qe"],
                     tail10=tail_drop(r10, 10000),
                     tail20=tail_drop(r20, 20000),
                     tail40=tail_drop(r40, 40000),
                     used10=r10["used"], used20=r20["used"],
                     pur10=r10["pur"], pur20=r20["pur"]))
    r = recs[-1]
    print("seed %-4d QE: 10k=%.4f  20k=%.4f  40k=%.4f | dQE(20k-10k)=%+.4f (%+.2f%%)"
          % (r["seed"], r["q10"], r["q20"], r["q40"], r["d20_10"], 100 * r["rel20_10"]))
    print("          still-falling in last 2000 steps: 10k %+.2f%%  20k %+.2f%%  40k %+.2f%%"
          % (100 * r["tail10"], 100 * r["tail20"], 100 * r["tail40"]))
    print("          purity %.4f -> %.4f, nodes used %d -> %d"
          % (r["pur10"], r["pur20"], r["used10"], r["used20"]))
print()

d = np.array([r["d20_10"] for r in recs])
rel = np.array([r["rel20_10"] for r in recs])
n_down = int((d < 0).sum())
mean_drop = float(d.mean())
mean_rel = float(rel.mean())
t40 = np.mean([abs(r["tail40"]) for r in recs])

# Threshold (most reasonable reading): prediction holds if QE_20k < QE_10k on the
# majority of seeds (>=2 of 3) AND the mean relative drop is >= 1% (i.e. a real
# effect, not noise).  Convergence probe: |QE change| over last 2000 steps.
supported = (n_down >= 2) and (mean_rel <= -0.01)
verdict = "SUPPORTED" if supported else "REJECTED"

print("mean dQE(20k-10k) = %+.5f  (mean relative %+.2f%%), seeds with QE decrease: %d/3"
      % (mean_drop, 100 * mean_rel, n_down))
print("mean |QE change| over last 2000 steps at 40k (plateau probe) = %.2f%%" % (100 * t40))

print('RESULT: {"verdict": "%s", "evidence": "Reading: QE_20k < QE_10k on the majority of 3 seeds with a >=1%% mean drop; observed dQE(20k-10k) mean %+.5f (%+.2f%%), %d/3 seeds improved (per-seed %s), so doubling steps does %s QE.", "numbers": {"seeds": [%s], "qe_10k": [%s], "qe_20k": [%s], "qe_40k": [%s], "dQE_20k_minus_10k": [%s], "mean_dQE": %.5f, "mean_rel_dQE_pct": %.2f, "n_seeds_improved": %d, "mean_abs_tail_change_pct_40k": %.2f}}'
      % (verdict, mean_drop, 100 * mean_rel, n_down,
         ", ".join("%+.4f" % r["d20_10"] for r in recs),
         "reduce" if supported else "not reduce",
         ", ".join(str(r["seed"]) for r in recs),
         ", ".join("%.4f" % r["q10"] for r in recs),
         ", ".join("%.4f" % r["q20"] for r in recs),
         ", ".join("%.4f" % r["q40"] for r in recs),
         ", ".join("%+.5f" % r["d20_10"] for r in recs),
         mean_drop, 100 * mean_rel, n_down, 100 * t40))
