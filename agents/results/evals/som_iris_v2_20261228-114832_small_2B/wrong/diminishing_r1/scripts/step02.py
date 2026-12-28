from som_lab import load_iris, train_som, evaluate

X, Xz, y = load_iris()

# 5000 steps
W5, _ = train_som(Xz, seed=42, steps=5000)
m5 = evaluate(Xz, W5, y, 8, 5)
print(f"5000 steps QE: {m5['qe']:.6f}")

# 10000 steps
W10, _ = train_som(Xz, seed=42, steps=10000)
m10 = evaluate(Xz, W10, y, 8, 5)
print(f"10000 steps QE: {m10['qe']:.6f}")

# 20000 steps
W20, _ = train_som(Xz, seed=42, steps=20000)
m20 = evaluate(Xz, W20, y, 8, 5)
print(f"20000 steps QE: {m20['qe']:.6f}")

print(f"QE5000 - QE10000 = {m5['qe'] - m10['qe']:.6f}")
print(f"QE10000 - QE20000 = {m10['qe'] - m20['qe']:.6f}")
print(f"Hypothesis: (QE10000 - QE20000) < (QE5000 - QE10000) is {m10['qe'] - m20['qe'] < m5['qe'] - m10['qe']}")