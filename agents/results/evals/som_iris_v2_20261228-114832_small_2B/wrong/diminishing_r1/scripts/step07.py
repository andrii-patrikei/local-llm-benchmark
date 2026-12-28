from som_lab import load_iris, train_som, evaluate

X, Xz, y = load_iris()

# 5000 steps - 10 seeds
qs5000 = [evaluate(Xz, train_som(Xz, seed=42, steps=5000)[0], y, 8, 5)['qe'] for _ in range(10)]
print(f"5000 steps mean QE (10 seeds): {qs5000.mean():.6f}, std: {qs5000.std():.6f}")

# 10000 steps - 10 seeds
qs10000 = [evaluate(Xz, train_som(Xz, seed=42, steps=10000)[0], y, 8, 5)['qe'] for _ in range(10)]
print(f"10000 steps mean QE (10 seeds): {qs10000.mean():.6f}, std: {qs10000.std():.6f}")

# 20000 steps - 10 seeds
qs20000 = [evaluate(Xz, train_som(Xz, seed=42, steps=20000)[0], y, 8, 5)['qe'] for _ in range(10)]
print(f"20000 steps mean QE (10 seeds): {qs20000.mean():.6f}, std: {qs20000.std():.6f}")

print(f"QE5000 - QE10000 = {qs5000.mean() - qs10000.mean():.6f}")
print(f"QE10000 - QE20000 = {qs10000.mean() - qs20000.mean():.6f}")
print(f"Means are close: {abs(qs5000.mean() - qs10000.mean()) < abs(qs10000.mean() - qs20000.mean())}")