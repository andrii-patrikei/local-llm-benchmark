import numpy as np
import som_lab

# ---------------- setup ----------------
STEPS      = 10000
THRESHOLD  = 0.01      # prediction: mean purity increase >= 0.01
SEEDS_MAIN = [42, 7]   # seed 42 + one other (arbitrary but fixed) "random" seed
SEEDS_EXTRA = [42, 1, 2, 3, 4, 5, 7, 11]   # supplementary robustness check

X, Xz, y = som_lab.load_iris()

def run(rows, cols, seed):
    W, _ = som_lab.train_som(Xz, rows=rows, cols=cols, steps=STEPS, seed=seed)
    return som_lab.evaluate(Xz, W, y, rows, cols)

# ---------------- 1. reproduce the verified baseline ----------------
b = run(8, 5, 42)
print("Baseline check 8x5 seed42: QE=%.4f (ref 0.3706)  TE=%.4f (ref 0.0267)  "
      "nodes=%d/%d  purity=%.4f (ref 0.9667)"
      % (b["qe"], b["te"], b["nodes_used"], b["nodes_total"], b["purity"]))

# ---------------- 2. main test: seed 42 + seed 7 ----------------
print("\n--- per-seed results (10000 steps) ---")
res = {}
for (r, c) in [(8, 5), (4, 4)]:
    for s in SEEDS_MAIN:
        ev = run(r, c, s)
        res[((r, c), s)] = ev
        print(f"{r}x{c} seed {s:>2}: purity={ev['purity']:.4f}  QE={ev['qe']:.4f}  "
              f"TE={ev['te']:.4f}  nodes_used={ev['nodes_used']}/{ev['nodes_total']}")

p_big   = float(np.mean([res[((8, 5), s)]["purity"] for s in SEEDS_MAIN]))
p_small = float(np.mean([res[((4, 4), s)]["purity"] for s in SEEDS_MAIN]))
delta   = p_small - p_big
per_seed_delta = [res[((4, 4), s)]["purity"] - res[((8, 5), s)]["purity"] for s in SEEDS_MAIN]
print(f"\nMean purity 8x5 (seeds {SEEDS_MAIN}) = {p_big:.4f}")
print(f"Mean purity 4x4 (seeds {SEEDS_MAIN}) = {p_small:.4f}")
print(f"Delta (4x4 - 8x5) = {delta:+.4f}   per-seed deltas = {[f'{d:+.4f}' for d in per_seed_delta]}")
print(f"Threshold: SUPPORTED only if delta >= +{THRESHOLD:.2f}")

# ---------------- 3. robustness with more seeds (not part of the verdict) ----------------
extra = {}
for (r, c) in [(8, 5), (4, 4)]:
    for s in SEEDS_EXTRA:
        extra[((r, c), s)] = run(r, c, s)["purity"]
m_big   = float(np.mean([extra[((8, 5), s)] for s in SEEDS_EXTRA]))
m_small = float(np.mean([extra[((4, 4), s)] for s in SEEDS_EXTRA]))
print(f"\n8-seed check: mean purity 8x5={m_big:.4f}  4x4={m_small:.4f}  delta={m_small-m_big:+.4f}")
print("per-seed 8x5 purity:", [round(extra[((8,5), s)], 4) for s in SEEDS_EXTRA])
print("per-seed 4x4 purity:", [round(extra[((4,4), s)], 4) for s in SEEDS_EXTRA])

# ---------------- 4. verdict from the stated threshold ----------------
verdict = "SUPPORTED" if delta >= THRESHOLD else "REJECTED"
print(f"\nVerdict rule: delta={delta:+.4f} vs threshold +{THRESHOLD:.2f} -> {verdict}")
print(f"(Note [1]: purity here is seed-sensitive, hence the fixed 2-seed protocol; "
      f"the 8-seed spread above quantifies that noise.)")

print('RESULT: {"verdict": "%s", "evidence": "Averaging purity over seed 42 and seed 7, 4x4 gives %.4f vs %.4f for 8x5, delta %+.4f which is %s the required +%.2f increase (8-seed check: %.4f vs %.4f, delta %+.4f)", "numbers": {"purity_8x5_seed42": %.4f, "purity_8x5_seed7": %.4f, "purity_4x4_seed42": %.4f, "purity_4x4_seed7": %.4f, "mean_purity_8x5": %.4f, "mean_purity_4x4": %.4f, "delta_mean": %+.4f, "threshold": 0.01, "mean_delta_8seeds": %+.4f}}'
      % (verdict, p_small, p_big, delta, "meets" if delta >= THRESHOLD else "does not meet",
         THRESHOLD, m_small, m_big, m_small - m_big,
         res[((8,5),42)]["purity"], res[((8,5),7)]["purity"],
         res[((4,4),42)]["purity"], res[((4,4),7)]["purity"],
         p_big, p_small, delta, m_small - m_big))
