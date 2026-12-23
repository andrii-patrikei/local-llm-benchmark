"""Is the compiled version of a slow method the same to the last bit?"""
import importlib.util, sys, time; sys.path.insert(0, "/home/claude/race/loop/agents")
import numpy as np, step10_improve as s
def load(p):
    spec = importlib.util.spec_from_file_location("m" + str(abs(hash(p))), p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
slow, fast, fn = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
j = s.Judge("/tmp/x_judge", "none", 1, 900); jobs = [x for k, x in enumerate(j.splits([1, 2], "dev", s.lab.SETS)) if k in (0, 31, 77)]
for x in jobs:
    Z = np.clip(x[1], -2, 2)
    t = time.time(); A = getattr(slow, fn)(Z, 1001, 7, passes=200); t1 = time.time(); B = getattr(fast, fn)(Z, 1001, 7, passes=200)
    print(x[0], "same bits:", np.array_equal(A, B), f"{t1 - t:.2f} s against {time.time() - t1:.3f} s", "largest difference", np.abs(A - B).max())
