from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()

# Train 8x5 (baseline) with 500 seeds
W85_500, _ = train_som(Xz, seed=42, rows=8, cols=5)
m85_500 = evaluate(Xz, W85_500, y, 8, 5)

# Train 20x2 grid with 500 seeds
W202_500, _ = train_som(Xz, seed=42, rows=20, cols=2)
m202_500 = evaluate(Xz, W202_500, y, 20, 2)

print("8x5 (500 seeds):", m85_500)
print("20x2 (500 seeds):", m202_500)

# Compare means
print("\nQE 8x5 mean:", float(m85_500["qe"].mean()))
print("QE 20x2 mean:", float(m202_500["qe"].mean()))
print("TE 8x5 mean:", float(m85_500["te"].mean()))
print("TE 20x2 mean:", float(m202_500["te"].mean()))

# Check hypothesis
qe_lowers = float(m202_500["qe"].mean()) < float(m85_500["qe"].mean())
te_lowers = float(m202_500["te"].mean()) < float(m85_500["te"].mean())
print(f"\nQE lowered by 20x2: {qe_lowers}")
print(f"TE lowered by 20x2: {te_lowers}")