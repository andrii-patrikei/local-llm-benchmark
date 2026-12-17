"""
Hypothesis: halving the sigma (neighbourhood-width) decay rate raises TE, with QE ~ unchanged.

"sigma decay rate halved" is ambiguous, so three readings are tested:
  A (primary) : exponential decay EXPONENT halved  -> sigma: 3.0 -> sqrt(3.0*0.5)=1.2247  (slower decay, wider final nbhd)
  B           : FINAL sigma halved                 -> sigma: 3.0 -> 0.25                 (faster decay, narrower nbhd)
  C           : INITIAL sigma halved               -> sigma: 1.5 -> 0.5
Baseline: sigma 3.0 -> 0.5, TE=0.0267 (=4/150 samples), QE=0.3706.
Prediction threshold: TE > 0.0267.
Background [3] is the only relevant hit (it discusses TE as an absolute/relative quantity,
grid size affecting TE); [1],[2],[4] are about quantisation error geometry, not topology.
"""
import json
import numpy as np
import som_lab

X, Xz, y = som_lab.load_iris()
ROWS, COLS, STEPS = 8, 5, 10000
BASE_TE, BASE_QE = 0.0267, 0.3706
BASE_SIGMA = (3.0, 0.5)
SEEDS = list(range(20))          # 20 seeds per setting
QE_SIMILAR_TOL = 0.05            # "QE remains similar" := |delta mean QE| <= 0.05 (~13% of 0.37)

def run(seed, sigma):
    W, info = som_lab.train_som(Xz, rows=ROWS, cols=COLS, steps=STEPS, seed=seed, sigma=sigma)
    return som_lab.evaluate(Xz, W, y, ROWS, COLS)

def summarize(tag, res):
    te = np.array([r["te"] for r in res]); qe = np.array([r["qe"] for r in res])
    nu = np.array([r["nodes_used"] for r in res]); pu = np.array([r["purity"] for r in res])
    print(f"{tag:28s} n={len(res):3d}  TE mean={te.mean():.4f} med={np.median(te):.4f} "
          f"max={te.max():.4f} frac(TE>0.0267)={np.mean(te > BASE_TE + 1e-12):.2f}  "
          f"QE mean={qe.mean():.4f}  nodes_used={nu.mean():.1f}  purity={pu.mean():.4f}")
    return te, qe

print("=== baseline reproduction (seed 42, sigma 3.0->0.5) ===")
b42 = run(42, BASE_SIGMA)
print(f"seed 42 baseline: QE={b42['qe']:.4f} (benchmark {BASE_QE})  TE={b42['te']:.4f} (benchmark {BASE_TE})  "
      f"nodes_used={b42['nodes_used']}/{b42['nodes_total']}  purity={b42['purity']:.4f}")

print("\n=== multi-seed baselines ===")
base_res = [run(s, BASE_SIGMA) for s in SEEDS]
b_te, b_qe = summarize("baseline sigma 3.0->0.5", base_res)

SIGMAS = {
    "A halved decay exponent": (3.0, float(np.sqrt(3.0 * 0.5))),
    "B halved final sigma":    (3.0, 0.25),
    "C halved initial sigma":  (1.5, 0.5),
}

out = {"baseline_seed42": {"qe": round(b42["qe"], 4), "te": round(b42["te"], 4)}}
results = {}
for name, sig in SIGMAS.items():
    res = [run(s, sig) for s in SEEDS]
    v_te, v_qe = summarize(f"{name} sigma {sig[0]}->{sig[1]:.4f}", res)
    wins = int(np.sum(v_te > b_te)); ties = int(np.sum(v_te == b_te)); losses = int(np.sum(v_te < b_te))
    dte = float(v_te.mean() - b_te.mean()); dqe = float(v_qe.mean() - b_qe.mean())
    print(f"   paired vs baseline: wins={wins} ties={ties} losses={losses}  dTE={dte:+.4f}  dQE={dqe:+.4f}")
    results[name] = dict(sigma=list(sig), te_mean=round(float(v_te.mean()), 4),
                         qe_mean=round(float(v_qe.mean()), 4), dTE=round(dte, 4), dQE=round(dqe, 4),
                         win_rate=round(wins / len(SEEDS), 3),
                         frac_TE_gt_baseline=round(float(np.mean(v_te > BASE_TE + 1e-12)), 3),
                         te_seed42_proxy=round(float(v_te[SEEDS.index(0)]), 4))
    out[name] = results[name]

# ---- decision on the PRIMARY reading A (decay rate halved => slower decay) ----
A = results["A halved decay exponent"]
qe_ok_A = abs(A["dQE"]) <= QE_SIMILAR_TOL
supported_A = (A["dTE"] > 0.0067) and (A["win_rate"] > 0.5) and qe_ok_A
rejected_A  = (A["dTE"] <= 0.0) or (A["win_rate"] < 0.4)
verdict = "SUPPORTED" if supported_A else ("REJECTED" if rejected_A else "INCONCLUSIVE")

print("\n=== decision (primary reading A: decay exponent halved, sigma 3.0->1.2247) ===")
print(f"threshold for 'TE increases': dTE > +1/150 = +0.0067 and win-rate > 0.5 and |dQE| <= {QE_SIMILAR_TOL}")
print(f"A: dTE={A['dTE']:+.4f}, win_rate={A['win_rate']:.2f}, dQE={A['dQE']:+.4f}, "
      f"frac(TE>0.0267)={A['frac_TE_gt_baseline']:.2f} -> {verdict}")
print("robustness (other readings): " +
      ", ".join(f"{k}: dTE={v['dTE']:+.4f}, win={v['win_rate']:.2f}" for k, v in results.items() if k != "A halved decay exponent"))

RESULT: None
print("RESULT: " + json.dumps({
    "verdict": verdict,
    "evidence": (f"Reading tested = decay exponent halved (sigma 3.0->1.2247 vs baseline 3.0->0.5); over 20 seeds "
                 f"TE {A['te_mean']:.4f} vs baseline {b_te.mean():.4f} (dTE={A['dTE']:+.4f}, win-rate {A['win_rate']:.2f}), "
                 f"QE {A['qe_mean']:.4f} vs {b_qe.mean():.4f} (dQE={A['dQE']:+.4f}), only {A['frac_TE_gt_baseline']:.0%} "
                 f"of seeds exceeded the 0.0267 threshold; halving final sigma instead gave dTE={results['B halved final sigma']['dTE']:+.4f}."),
    "numbers": {"baseline_seed42_qe": round(b42["qe"], 4), "baseline_seed42_te": round(b42["te"], 4),
                "baseline_te_mean_20seeds": round(float(b_te.mean()), 4),
                "baseline_qe_mean_20seeds": round(float(b_qe.mean()), 4),
                "A_sigma": list(SIGMAS["A halved decay exponent"]), "A_te_mean": A["te_mean"],
                "A_qe_mean": A["qe_mean"], "A_dTE": A["dTE"], "A_dQE": A["dQE"],
                "A_win_rate": A["win_rate"], "A_frac_TE_gt_0.0267": A["frac_TE_gt_baseline"],
                "B_dTE": results["B halved final sigma"]["dTE"],
                "C_dTE": results["C halved initial sigma"]["dTE"],
                "n_seeds": len(SEEDS)}}))
