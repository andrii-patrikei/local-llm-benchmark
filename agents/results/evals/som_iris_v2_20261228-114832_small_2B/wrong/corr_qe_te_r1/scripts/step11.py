from som_lab import load_iris, train_many, evaluate_many
import numpy as np

X, Xz, y = load_iris()

# Train with 50 seeds
Ws = train_many(Xz, seeds=range(50))

# Evaluate all
m = evaluate_many(Xz, Ws, y, 8, 5)

# Check the 12 seeds with zero TE
zero_te_indices = np.where(m["te"] == 0.0)[0]
print("Zero TE indices:", zero_te_indices)
print("QE values at zero TE indices:", m["qe"][zero_te_indices])
print("TE values at zero TE indices:", m["te"][zero_te_indices])

# Check the other 38 seeds
other_te_indices = np.where(m["te"] > 0)[0]
other_qe = m["qe"][other_te_indices]
other_te = m["te"][other_te_indices]
corr_other = np.corrcoef(other_qe, other_te)[0, 1]
print(f"Correlation (other 38 seeds): {corr_other:.4f}")