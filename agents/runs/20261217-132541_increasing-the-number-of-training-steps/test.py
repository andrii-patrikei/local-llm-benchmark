"""
Test: does doubling training steps (10k -> 20k) lower the SOM quantisation error
on z-scored iris, 8x5 grid, seed 42, and across other seeds?

Reading used: the testable claim is the "prediction" -- QE(20k, seed 42) < 0.3706
(strictly).  Because the hypothesis text also mentions "a new seed", the claim is
also checked as a *paired* comparison (same seed, 10k vs 20k) over 8 seeds, so a
single lucky/unlucky seed cannot decide the verdict.
Background: [3] confirms QE is the sample->BMU distance measure used here;
[2] is why we must average over seeds rather than trust one.
"""
import numpy as np
import som_lab

X, Xz, y = som_lab.load_iris()
ROWS, COLS = 8, 5
BASE_QE = 0.3706      # reported baseline QE, seed 42, 10k steps
BASE_W0 = 0.3496      # reported QE of the random start, seed 42

def run(seed, steps, record_every=0):
    W, info = som_lab.train_som(Xz, rows=ROWS, cols=COLS, steps=steps,
                                alpha=(0.5, 0.01), sigma=(3.0, 0.5),
                                seed=seed, record_every=record_every)
    m = som_lab.evaluate(Xz, W, y, ROWS, COLS)
    return m, W, info

# ---------- 1. reproduce the baseline (seed 42, 10k) ----------
m0, _, info0 = run(42, 10000)
w0_qe = som_lab.quantisation_error(som_lab.distances(Xz, info0["W0"]))
print(f"[start] random-start QE (seed 42): {w0_qe:.4f}   reported {BASE_W0:.4f}")
print(f"[base ] seed 42 @10k: QE={m0['qe']:.4f} TE={m0['te']:.4f} "
      f"used={m0['nodes_used']}/{m0['nodes_total']} purity={m0['purity']:.4f}   "
      f"reported 0.3706/0.0267/35/0.9667")
repro_ok = abs(m0["qe"] - BASE_QE) <= 0.02
print(f"[base ] reproduction within 0.02 of the stated baseline: {repro_ok}")

# ---------- 2. seed 42, 20k steps, with a QE trace ----------
m1, _, info1 = run(42, 20000, record_every=1000)
tr = {s: q for s, q in info1["qe_trace"]}
print("[trace] seed 42, 20k run:",
      {s: round(tr[s], 4) for s in sorted(tr) if s % 2000 == 0 or s in (9000, 10000, 11000)})
print(f"[20k  ] seed 42 @20k: QE={m1['qe']:.4f} TE={m1['te']:.4f} "
      f"used={m1['nodes_used']}/{m1['nodes_total']} purity={m1['purity']:.4f}")
strict_yes = m1["qe"] < BASE_QE
strict_vs_own = m1["qe"] < m0["qe"]
print(f"[test ] QE(20k, seed42)={m1['qe']:.4f} < {BASE_QE} ? {strict_yes} "
      f"(delta vs own 10k: {m1['qe'] - m0['qe']:+.4f})")

# ---------- 3. paired comparison over several seeds ----------
seeds = [42, 0, 1, 2, 3, 7, 11, 2024]
rows, d10, d20 = [], [], []
for s in seeds:
    a, _, _ = run(s, 10000)
    b, _, _ = run(s, 20000)
    rows.append((s, a["qe"], b["qe"], b["qe"] - a["qe"]))
    d10.append(a["qe"]); d20.append(b["qe"])
print("\nseed |  QE@10k   QE@20k   delta(20k-10k)")
for s, a, b, d in rows:
    print(f"{s:5d} | {a:.4f}   {b:.4f}   {d:+.4f}")
d10 = np.array(d10); d20 = np.array(d20); diff = d20 - d10
mean_delta = float(diff.mean()); n_neg = int((diff < 0).sum()); n_tot = len(diff)
frac_neg = n_neg / n_tot
print(f"mean QE@10k={d10.mean():.4f}  mean QE@20k={d20.mean():.4f}  "
      f"mean delta={mean_delta:+.4f}  seeds improved {n_neg}/{n_tot} ({frac_neg:.2f})")

# ---------- 4. verdict ----------
# SUPPORTED  : seed-42 prediction holds (strictly lower than 0.3706) AND the effect
#              is general (mean paired delta < 0 and >=75% of seeds improved)
# REJECTED   : either the seed-42 prediction fails, or the paired effect is not
#              consistently negative
# INCONCLUSIVE: baseline could not be reproduced AND the seed-42 test is borderline
supported = strict_yes and (mean_delta < 0) and (frac_neg >= 0.75)
if supported:
    verdict = "SUPPORTED"
elif repro_ok:
    verdict = "REJECTED"
else:
    verdict = "INCONCLUSIVE"

numbers = {
    "qe_10k_seed42": round(float(m0["qe"]), 4),
    "qe_20k_seed42": round(float(m1["qe"]), 4),
    "baseline_qe_reported": BASE_QE,
    "delta_20k_minus_baseline": round(float(m1["qe"]) - BASE_QE, 4),
    "delta_20k_minus_own_10k": round(float(m1["qe"]) - m0["qe"], 4),
    "mean_qe_10k_8seeds": round(float(d10.mean()), 4),
    "mean_qe_20k_8seeds": round(float(d20.mean()), 4),
    "mean_paired_delta": round(mean_delta, 4),
    "seeds_improved": f"{n_neg}/{n_tot}",
    "qe_trace_seed42_20k": {str(s): round(tr[s], 4) for s in sorted(tr) if s in (10000, 19000, 20000)},
    "qe_start_seed42": round(float(w0_qe), 4),
    "baseline_reproduced": bool(repro_ok),
}
print("numbers:", numbers)
print('RESULT: {"verdict": "%s", "evidence": "Seed 42 20k-step QE %.4f vs baseline %.4f (delta %+.4f) and paired mean delta %+.4f over 8 seeds with %d/%d seeds improved; strict decrease %s."}'
      % (m1["qe"], BASE_QE, m1["qe"] - BASE_QE, mean_delta, n_neg, n_tot, strict_yes),
      '-judgment:', verdict, 'numbers-see-printed-above}')
# (canonical machine-readable line)
print('RESULT: {"verdict": "%s", "evidence": "QE(20k,seed42)=%.4f vs baseline 0.3706 (delta %+.4f); paired 10k->20k mean delta %+.4f over 8 seeds, %d/%d seeds improved; strict decrease %s."}'
      % (verdict, m1["qe"], m1["qe"] - BASE_QE, mean_delta, n_neg, n_tot, strict_yes),
      'numbers=', numbers)
