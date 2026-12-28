from som_lab import *
import numpy as np

def continue_train(W, Xz, y, rows, cols, steps, alpha, sigma, non_setosa_only=True):
    """Continue training a SOM with constant alpha and sigma.
    
    If non_setosa_only=True, only train on non-setosa samples.
    Returns the final weights.
    """
    n = len(Xz)
    n_nodes = rows * cols
    n_features = Xz.shape[1]
    
    W = W.copy()
    
    # Get sample indices
    if non_setosa_only:
        setosa_mask = y == "setosa"
        sample_idx = np.where(~setosa_mask)[0]  # non-setosa samples
        n_samples = len(sample_idx)
    else:
        sample_idx = np.arange(n)
        n_samples = n
    
    # Training loop - cycle through samples
    for t in range(steps):
        a, s = schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t % n_samples]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = np.repeat(np.arange(rows), cols) - bmu // cols
        dc = np.tile(np.arange(cols), rows) - bmu % cols
        h = np.exp(-(dr ** 2 + dc ** 2) / (2.0 * s ** 2))
        W += a * h[:, None] * (x - W)
    
    return W

# Load data
X, Xz, y = load_iris()

# Train baseline maps
W_8x5, _ = train_som(Xz, rows=8, cols=5, seed=42)
W_16x10, _ = train_som(Xz, rows=16, cols=10, seed=42)

print("8x5 baseline W shape:", W_8x5.shape)
print("16x10 baseline W shape:", W_16x10.shape)

# Continue train for 2000 steps on non-setosa samples
W_8x5_new = continue_train(W_8x5, Xz, y, 8, 5, 2000, (0.013, 0.013), (1.0, 1.0), non_setosa_only=True)
W_16x10_new = continue_train(W_16x10, Xz, y, 16, 10, 2000, (0.013, 0.013), (1.0, 1.0), non_setosa_only=True)

print("8x5 new W shape:", W_8x5_new.shape)
print("16x10 new W shape:", W_16x10_new.shape)