from som_lab import load_iris, train_many, evaluate_many
import numpy as np

X, Xz, y = load_iris()

# Train with 50 seeds to check if they all complete
Ws = train_many(Xz, seeds=range(50))

# Check if all have shape
print("Shape of Ws:", Ws.shape)
print("Number of seeds with valid shape:", len(np.unique(Ws.shape)))

# Evaluate all
m = evaluate_many(Xz, Ws, y, 8, 5)

print("QE (50 seeds):", m["qe"].mean(), m["qe"].std())
print("TE (50 seeds):", m["te"].mean(), m["te"].std())

# Check for zero TE
te_zero_mask = m["te"] == 0.0
print("Zero TE count:", te_zero_mask.sum())
print("Zero TE indices:", np.where(te_zero_mask)[0])