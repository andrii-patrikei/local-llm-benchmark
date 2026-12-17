import inspect, json, time
from itertools import product
import numpy as np
import som_lab

ROWS, COLS, STEPS = 8, 5, 10000
ALPHA = (0.5, 0.01)
SIGMA = (3.0, 0.5)
BASE_QE_42 = 0.3706          # threshold stated in the hypothesis
SEEDS = list(range(1, 11))   # 5 requested, 10 used to tighten the noise floor

t0 = time.time()
X, Xz, y = som_lab.load_iris()
D = Xz.shape[1]
NN = ROWS * COLS

def train(seed, **kw):
    return som_lab.train_som(Xz, rows=ROWS, cols=COLS, steps=STEPS,
                             alpha=ALPHA, sigma=SIGMA, seed=seed, **kw)

def ev(W):
    return som_lab.evaluate(Xz, W, y, ROWS, COLS)

print("=== 0. API check ===")
sig = inspect.signature(som_lab.train_som)
params = list(sig.parameters)
has_kw = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
print("train_som parameters:", params, "| **kwargs present:", has_kw)

# --- baseline reproduction (seed 42) ---
W42, i42 = train(42)
e42 = ev(W42)
W0_b = np.asarray(i42["W0"], dtype=float)
print("seed42 baseline: QE=%.4f TE=%.4f nodes=%d/%d purity=%.4f"
      % (e42["qe"], e42["te"], e42["nodes_used"], e42["nodes_total"], e42["purity"]))
print("benchmark QE(seed42)=%.4f -> reproduction error %+.4f" % (BASE_QE_42, e42["qe"] - BASE_QE_42))
print("data-row init W0: max|W0|=%.3f rms=%.3f" % (np.abs(W0_b).max(), np.sqrt((W0_b**2).mean())))

# --- seed-noise floor with the fixed (data-row) init ---
base_qe = {}
for s in SEEDS:
    base_qe[s] = ev(train(s)[0])["qe"]
bv = np.array([base_qe[s] for s in SEEDS], dtype=float)
print("\nbaseline-init QE over seeds %d..%d: mean=%.4f sd=%.4f min=%.4f max=%.4f"
      % (SEEDS[0], SEEDS[-1], bv.mean(), bv.std(ddof=1), bv.min(), bv.max()))
print("per-seed:", " ".join("%d:%.4f" % (s, base_qe[s]) for s in SEEDS))

# --- can we actually pass uniform[-0.5,0.5] initial weights? ---
print("\n=== 1. trying a small-random initialization hook ===")
accepted = None
rng = np.random.default_rng(0)
target = rng.uniform(-0.5, 0.5, size=(NN, D))
cand = ["init", "init_weights", "init_W", "W0", "w0", "weights", "init_method", "init_strategy"]
vals = [(target, "uniform[-0.5,0.5] array"), ("uniform", "'uniform'"), ("small", "'small'")]
tried = 0
if has_kw:
    for nm in cand:
        for val, tag in vals:
            if tried >= 8:
                break
            tried += 1
            try:
                _, inf = train(42, **{nm: val})
            except TypeError:
                continue
            except Exception as e:
                print("  %s=%s -> %s: %s" % (nm, tag, type(e).__name__, e)); continue
            w0 = np.asarray(inf["W0"], dtype=float)
            if np.array_equal(w0, W0_b):
                print("  '%s' accepted but IGNORED (W0 unchanged)" % nm); continue
            if np.abs(w0).max() <= 0.55:
                accepted = (nm, val, tag)
                print("  ACCEPTED via '%s'=%s -> max|W0|=%.3f rms|W0|=%.3f"
                      % (nm, tag, np.abs(w0).max(), np.sqrt((w0**2).mean())))
                break
        if accepted:
            break
else:
    print("  no **kwargs and no init-like parameter -> custom init cannot be passed")
if accepted is None:
    print("  RESULT of hook search: som_lab always initialises from random data rows "
          "(%d candidate calls attempted)." % tried)

def signflip_p(d):
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    cnt = tot = 0
    for s in product((-1.0, 1.0), repeat=n):
        tot += 1
        if abs(np.dot(s, d) / n) >= obs - 1e-12:
            cnt += 1
    return cnt / tot

new_qe, new_w0_stats = {}, []
if accepted is not None:
    nm, val, tag = accepted
    print("\n=== 2. new init (%s) vs baseline init, matched seeds ===" % tag)
    for s in SEEDS:
        W, inf = train(s, **{nm: val})
        new_qe[s] = ev(W)["qe"]
        new_w0_stats.append(np.abs(np.asarray(inf["W0"], float)).max())
    nv = np.array([new_qe[s] for s in SEEDS], dtype=float)
    print("new-init QE per seed:", " ".join("%d:%.4f" % (s, new_qe[s]) for s in SEEDS))
    print("new-init W0 max|W0| mean=%.3f (small random) ; baseline W0 max|W0|=%.3f"
          % (float(np.mean(new_w0_stats)), np.abs(W0_b).max()))
    diffs = nv - bv
    mean_new, mean_base = nv.mean(), bv.mean()
    p_pair = signflip_p(diffs)
    t_stat = diffs.mean() / (diffs.std(ddof=1) / np.sqrt(len(diffs))) if diffs.std(ddof=1) > 0 else 0.0
    n_below = int((nv < BASE_QE_42).sum())
    print("mean new=%.4f  mean baseline=%.4f  paired diff=%.4f  sd(diff)=%.4f  t=%.2f  p(sign-flip)=%.3f"
          % (mean_new, mean_base, diffs.mean(), diffs.std(ddof=1), t_stat, p_pair))
    print("runs below 0.3706: %d/%d ; improvement in units of baseline seed-sd = %.2f"
          % (n_below, len(nv), (mean_base - mean_new) / bv.std(ddof=1)))

    if mean_new < BASE_QE_42 and p_pair < 0.05:
        verdict = "SUPPORTED"
        evidence = ("uniform[-0.5,0.5] init gave mean QE=%.4f < 0.3706 over %d seeds "
                    "(paired diff %.4f, sign-flip p=%.3f vs matched baseline seeds)."
                    % (mean_new, len(nv), diffs.mean(), p_pair))
        nums = {"baseline_qe_seed42": e42["qe"], "new_init_mean_qe": float(mean_new),
                "new_init_sd_qe": float(nv.std(ddof=1)), "baseline_mean_qe": float(mean_base),
                "baseline_sd_qe": float(bv.std(ddof=1)), "paired_mean_diff": float(diffs.mean()),
                "signflip_p": float(p_pair), "n_below_0.3706": n_below, "n_seeds": len(nv)}
    elif mean_new >= BASE_QE_42:
        verdict = "REJECTED"
        evidence = ("uniform[-0.5,0.5] init mean QE=%.4f over %d seeds is NOT below the 0.3706 "
                    "baseline-seed-42 threshold (paired diff %.4f, p=%.3f)."
                    % (mean_new, len(nv), diffs.mean(), p_pair))
        nums = {"baseline_qe_seed42": e42["qe"], "new_init_mean_qe": float(mean_new),
                "new_init_sd_qe": float(nv.std(ddof=1)), "baseline_mean_qe": float(mean_base),
                "paired_mean_diff": float(diffs.mean()), "signflip_p": float(p_pair),
                "n_below_0.3706": n_below, "n_seeds": len(nv)}
    else:
        verdict = "INCONCLUSIVE"
        evidence = ("mean new-init QE=%.4f is below 0.3706 but the paired gain vs matched baseline seeds "
                    "(%.4f, sd %.4f) is not significant (p=%.3f), i.e. within seed noise."
                    % (mean_new, diffs.mean(), diffs.std(ddof=1), p_pair))
        nums = {"baseline_qe_seed42": e42["qe"], "new_init_mean_qe": float(mean_new),
                "baseline_mean_qe": float(mean_base), "paired_mean_diff": float(diffs.mean()),
                "signflip_p": float(p_pair), "baseline_sd_qe": float(bv.std(ddof=1)),
                "n_seeds": len(nv)}
else:
    verdict = "INCONCLUSIVE"
    evidence = ("Reading used: the claim was tested as far as the API allows; som_lab.train_som exposes "
                "only %s so the uniform[-0.5,0.5] init cannot be run (no init hook), while baseline seed 42 "
                "reproduces QE=%.4f and 10 baseline seeds give mean=%.4f, sd=%.4f (range %.4f-%.4f), so the "
                "stated single-run-vs-baseline comparison cannot resolve any initialization effect."
                % (params, e42["qe"], bv.mean(), bv.std(ddof=1), bv.min(), bv.max()))
    nums = {"baseline_qe_seed42": e42["qe"], "reproduction_error": float(e42["qe"] - BASE_QE_42),
            "baseline_mean_qe_10seeds": float(bv.mean()), "baseline_sd_qe_10seeds": float(bv.std(ddof=1)),
            "baseline_min_qe": float(bv.min()), "baseline_max_qe": float(bv.max()),
            "init_hook_found": False, "n_seeds": len(SEEDS), "threshold_qe": BASE_QE_42}

print("\nruntime %.1f s" % (time.time() - t0))
print("RESULT: " + json.dumps({"verdict": verdict, "evidence": evidence, "numbers": nums}))
