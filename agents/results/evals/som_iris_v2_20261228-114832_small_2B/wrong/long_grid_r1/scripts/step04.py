from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()

# Train 8x5 (baseline)
W85, _ = train_som(Xz, seed=42)
m85 = evaluate(Xz, W85, y, 8, 5)

# Train 20x2 grid with 200 seeds
W202, _ = train_som(Xz, seed=42, rows=20, cols=2)
m202 = evaluate(Xz, W202, y, 20, 2)

print("20x2 grid:", m202)
print("Mean QE 8x5:", float(m85["qe"].mean()))
print("Mean QE 20x2:", float(m202["qe"].mean()))
print("Mean TE 8x5:", float(m85["te"].mean()))
print("Mean TE 20x2:", float(m202["te"].mean()))