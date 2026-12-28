from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()

# Train 8x5 (baseline) with 500 seeds
W85_500, _ = train_som(Xz, seed=42, rows=8, cols=5)
m85_500 = evaluate(Xz, W85_500, y, 8, 5)

# Train 20x2 grid with 500 seeds
W202_500, _ = train_som(Xz, seed=42, rows=20, cols=2)
m202_500 = evaluate(Xz, W202_500, y, 20, 2)

# Compare means across seeds
qe_8x5 = float(m85_500["qe"].mean())
qe_202 = float(m202_500["qe"].mean())
te_8x5 = float(m85_500["te"].mean())
te_202 = float(m202_500["te"].mean())

print("8x5 mean:", qe_8x5, "TE mean:", te_8x5)
print("20x2 mean:", qe_202, "TE mean:", te_202)

# Check hypothesis
qe_lowers = qe_202 < qe_8x5
te_lowers = te_202 < te_8x5
print(f"\nQE lowered by 20x2: {qe_lowers}")
print(f"TE lowered by 20x2: {te_lowers}")