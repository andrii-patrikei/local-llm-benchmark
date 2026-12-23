"""Is the compiled k-means the same as the one in the lab, to the last bit?"""
import sys, time; sys.path.insert(0, "/home/claude/race/engine/fastlab"); sys.path.append("/home/claude/race/loop/agents")
import numpy as np, movement_lab as m
rng = np.random.default_rng(5); slow = fast = 0; n = bad = 0
for t in range(260):
    p, k, N = int(rng.integers(2, 41)), int(rng.integers(2, 41)), int(rng.choice([25, 49, 100, 384, 432]))
    U = rng.normal(size=(N, p)) + 3 * rng.integers(0, 3, size=(N, 1)); U = m.unit_rows(U) if t % 2 else U
    if t % 7 == 0: U = np.round(U)                                      # many equal rows: ties and empty groups
    k = min(k, N)
    a = time.perf_counter(); A = m._slow_kmeans(U, k, t, 3); b = time.perf_counter(); B = m.kmeans(U, k, t, 3); c = time.perf_counter()
    slow, fast, n = slow + b - a, fast + c - b, n + 1; bad += not (np.array_equal(A[0], B[0]) and np.array_equal(A[1], B[1]))
print(n, "random cases, different:", bad, f"| {slow:.2f} s against {fast:.2f} s")
