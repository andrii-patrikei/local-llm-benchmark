"""Logistic map: bifurcation + Lyapunov data, correctness checks.

Map: x(n+1) = r * x(n) * (1 - x(n)), x0 = 0.2.
Plot data: 1200 r values in [2.5, 4.0], discard 500 transient steps,
keep the next 200 x values per r; lambda(r) = mean of ln|r(1-2x)| over kept steps.
"""
import math
import time

import numpy as np

X0 = 0.2
N_TRANS = 500
N_KEEP = 200


def bifurcation(r_values, x0=X0, n_trans=N_TRANS, n_keep=N_KEEP):
    """Fast vectorized version: all r values advanced simultaneously."""
    r_values = np.asarray(r_values, dtype=float)
    X = np.full(r_values.shape, x0)
    for _ in range(n_trans):
        X = r_values * X * (1.0 - X)
    kept = np.empty((r_values.size, n_keep), dtype=float)
    lam_sum = np.zeros(r_values.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(n_keep):
            X = r_values * X * (1.0 - X)
            kept[:, i] = X
            lam_sum += np.log(np.abs(r_values * (1.0 - 2.0 * X)))
    return kept, lam_sum / n_keep


def scalar_orbit(r, x0=X0, n_trans=N_TRANS, n_keep=N_KEEP):
    """Plain-loop reference implementation for one r."""
    x = x0
    for _ in range(n_trans):
        x = r * x * (1.0 - x)
    xs, s = [], 0.0
    for _ in range(n_keep):
        x = r * x * (1.0 - x)
        xs.append(x)
        s += math.log(abs(r * (1.0 - 2.0 * x)))
    return np.array(xs), s / n_keep


def count_clusters(vals, gap=1e-3):
    """Number of distinct values in vals, merging points closer than gap."""
    s = np.sort(vals)
    return 1 + int(np.sum(np.diff(s) > gap))


t0 = time.time()
r_grid = np.linspace(2.5, 4.0, 1200)
kept, lam = bifurcation(r_grid)
print(f"computed bifurcation data: kept shape={kept.shape}, lam shape={lam.shape}, "
      f"{time.time()-t0:.1f} s")

# ---- reference vs fast version (same tie/order rule: identical iteration) ----
print("\n[reference check] vectorized vs plain scalar loop:")
worst = 0.0
for rr in [2.7, 3.0, 3.2, 3.5, 3.9, 4.0]:
    i = int(np.argmin(np.abs(r_grid - rr)))
    xs_s, lam_s = scalar_orbit(r_grid[i])
    dx = np.max(np.abs(kept[i] - xs_s))
    dl = abs(lam[i] - lam_s)
    worst = max(worst, dx, dl)
    print(f"  r={r_grid[i]:.6f}: max|x_vec-x_scalar|={dx:.3e}, |lam_vec-lam_scalar|={dl:.3e}")
print(f"  worst deviation over all tested r: {worst:.3e}")

# ---- check 1: lambda(4.0) close to ln 2 ----
ln2 = math.log(2.0)
i4 = int(np.argmin(np.abs(r_grid - 4.0)))
print(f"\n[check 1] lambda(r=4.0):")
print(f"  from plot data (200 kept steps): {lam[i4]:.4f}")
print(f"  expected ln 2                  : {ln2:.4f}  (diff {lam[i4]-ln2:+.4f})")
# independent high-precision estimate: 200k kept steps
x = X0
for _ in range(1000):
    x = 4.0 * x * (1.0 - x)
s = 0.0
n = 200_000
with np.errstate(divide="ignore"):
    for _ in range(n):
        x = 4.0 * x * (1.0 - x)
        s += math.log(abs(4.0 * (1.0 - 2.0 * x)))
print(f"  long-run estimate (200k steps) : {s/n:.4f}  (diff from ln2 {s/n-ln2:+.4f})")

# ---- check 2: r=3.2 two-cycle vs closed form ----
i32 = int(np.argmin(np.abs(r_grid - 3.2)))
r32 = r_grid[i32]
xs_s, lam_s = scalar_orbit(r32)
xp = (r32 + 1 + math.sqrt((r32 - 3) * (r32 + 1))) / (2 * r32)
xm = (r32 + 1 - math.sqrt((r32 - 3) * (r32 + 1))) / (2 * r32)
a, b = xs_s[-1], xs_s[-2]
print(f"\n[check 2] r={r32:.6f} (grid point nearest 3.2):")
print(f"  closed-form 2-cycle: x+={xp:.6f}, x-={xm:.6f}")
print(f"  orbit last two x   : {a:.6f}, {b:.6f}")
print(f"  |a-x+|={abs(a-xp):.2e}, |b-x-|={abs(b-xm):.2e}, "
      f"|a-x-|={abs(a-xm):.2e}, |b-x+|={abs(b-xp):.2e}")
print(f"  cycle condition f(f(a))-a = {r32*(r32*a*(1-a))*(1-r32*a*(1-a))-a:.2e}")

# ---- check 3: lambda sign at 3.2 and 3.9 ----
i39 = int(np.argmin(np.abs(r_grid - 3.9)))
print(f"\n[check 3] lambda signs:")
print(f"  lambda(r={r32:.4f}) = {lam[i32]:+.4f}  (< 0 expected)")
print(f"  lambda(r={r_grid[i39]:.4f}) = {lam[i39]:+.4f}  (> 0 expected)")

# ---- check 4: period doublings ----
# (a) lambda on the plot grid. lambda = 0 exactly at a bifurcation, and
#     lambda < 0 BETWEEN doublings (2-cycle, 4-cycle, ... are stable there),
#     so lambda sign changes do NOT mark the doublings; the first - -> +
#     crossing marks the onset of chaos (cascade accumulation point).
i3 = int(np.argmin(np.abs(r_grid - 3.0)))
i3449 = int(np.argmin(np.abs(r_grid - 3.449)))
print(f"\n[check 4a] lambda near the expected doublings (200-step estimate):")
print(f"  lambda(r={r_grid[i3]:.4f}) = {lam[i3]:+.4f}   (~0 expected at r=3)")
print(f"  lambda(r={r_grid[i3449]:.4f}) = {lam[i3449]:+.4f}  (~0 expected at r=3.449)")
ups, downs = [], []
for i in range(len(r_grid) - 1):
    if lam[i] < 0.0 <= lam[i + 1]:
        ups.append(r_grid[i] + (0 - lam[i]) * (r_grid[i+1]-r_grid[i]) / (lam[i+1]-lam[i]))
    if lam[i] > 0.0 >= lam[i + 1]:
        downs.append(r_grid[i] + (0 - lam[i]) * (r_grid[i+1]-r_grid[i]) / (lam[i+1]-lam[i]))
print(f"  first lambda - -> + crossing (onset of chaos): r = {ups[0]:.4f} "
      f"(expected ~3.5699 = accumulation point of the doubling cascade)")
print("  analytical cross-check: the 2-cycle closed form is real only for "
      "(r-3)(r+1) >= 0, i.e. born exactly at r = 3.")

# (b) data-driven doubling detection: cluster counting with very long
# transients (200k steps) to kill critical slowing down near bifurcations.
print("[check 4b] doubling points found from data (200k transient steps, "
      "clusters in last 100 of 300 kept x, gap 1e-3):")
for lo, hi, k in [(2.999, 3.001, 2), (3.4490, 3.4500, 4)]:
    rs = np.linspace(lo, hi, 401)
    kf, _ = bifurcation(rs, n_trans=200_000, n_keep=300)
    counts = np.array([count_clusters(kf[j, -100:], gap=1e-3) for j in range(rs.size)])
    found = next((rs[j] for j in range(rs.size) if counts[j] >= k), None)
    print(f"  attractor first reaches {k} distinct values near r = {found:.5f} "
          f"(expected {'~3.0' if k == 2 else '~3.44949'})")

# ---- stats for plotting decisions + save ----
finite = np.isfinite(lam)
print(f"\n[stats] lam: min={lam[finite].min():.4f}, max={lam[finite].max():.4f}, "
      f"non-finite count={(~finite).sum()}")
np.savez_compressed("tmp/bif.npz", r_grid=r_grid, kept=kept, lam=lam)
print("saved tmp/bif.npz")
