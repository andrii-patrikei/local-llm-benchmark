import subprocess, os, movement_lab as ml, numpy as np
res = subprocess.run(['python', '-c', '''import movement_lab as ml, numpy as np
print("keys", list(ml.load("movement_dev.npz").keys()))
X, y, child = ml.load("movement_dev.npz")
print("X_rqa", X.shape, "y", y.shape, "child", child)
print("score robust_map seeds(1)", ml.score(ml.robust_map, seeds=(1,)))
print("score robust_links passes1000 seeds(1)", ml.score(ml.robust_links, seeds=(1,), passes=1000))
print("score robust_links passes100 seeds(1)", ml.score(ml.robust_links, seeds=(1,), passes=100))
'''], capture_output=True, text=True)
print('stdout', res.stdout)
print('stderr', res.stderr)
print('return', res.returncode)
