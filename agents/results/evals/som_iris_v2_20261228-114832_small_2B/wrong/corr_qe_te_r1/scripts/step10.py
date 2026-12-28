from som_lab import load_iris, train_many, evaluate_many
import numpy as np

X, Xz, y = load_iris()

# Train with 50 seeds
Ws = train_many(Xz, seeds=range(50))

# Evaluate all
m = evaluate_many(Xz, Ws, y, 8, 5)

# Filter out zero TE
non_zero_te_mask = m["te"] > 0
non_zero_te = m["te"][non_zero_te_mask]
non_zero_qe = m["qe"][non_zero_te_mask]

print("Non-zero TE count:", non_zero_te.sum())
print("Non-zero TE mean:", non_zero_te.mean())
print("Non-zero TE std:", non_zero_te.std())
print("Non-zero QE mean:", non_zero_qe.mean())
print("Non-zero QE std:", non_zero_qe.std())

# Check correlation
corr = np.corrcoef(non_zero_qe, non_zero_te)[0, 1]
print(f"Correlation (non-zero): {corr:.4f}")
print(f"Correlation > 0.1: {corr > 0.1}")