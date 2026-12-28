from som_lab import load_iris, train_many, evaluate_many
import numpy as np

X, Xz, y = load_iris()

# Train with 200 seeds
Ws = train_many(Xz, seeds=range(200))

# Evaluate all
m = evaluate_many(Xz, Ws, y, 8, 5)

print("QE values (200 seeds):", m["qe"].values)
print("TE values (200 seeds):", m["te"].values)

# Check correlation
qe = m["qe"].values
te = m["te"].values
corr = np.corrcoef(qe, te)[0, 1]
print(f"Correlation: {corr:.4f}")

# Check if correlation > 0.1
print(f"Correlation > 0.1: {corr > 0.1}")