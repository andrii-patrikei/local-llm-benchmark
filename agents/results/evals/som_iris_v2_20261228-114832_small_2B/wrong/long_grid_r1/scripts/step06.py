from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()

# Train 8x5 (baseline) with 200 seeds
W85_200, _ = train_som(Xz, seed=42, rows=8, cols=5)
m85_200 = evaluate(Xz, W85_200, y, 8, 5)

# Train 20x2 grid with 200 seeds
W202_200, _ = train_som(Xz, seed=42, rows=20, cols=2)
m202_200 = evaluate(Xz, W202_200, y, 20, 2)

print("8x5 (200 seeds):", m85_200)
print("20x2 (200 seeds):", m202_200)

# Compare means
print("\nQE 8x5 mean:", float(m85_200["qe"].mean()))
print("QE 20x2 mean:", float(m202_200["qe"].mean()))
print("TE 8x5 mean:", float(m85_200["te"].mean()))
print("TE 20x2 mean:", float(m202_200["te"].mean()))

# Check hypothesis
qe_lowers = float(m85_200["qe"].mean()) < float(m202_200["qe"].mean())
te_lowers = float(m85_200["te"].mean()) < float(m202_200["te"].mean())
print(f"\nQE lowered by 20x2: {qe_lowers}")
print(f"TE lowered by 20x2: {te_lowers}")