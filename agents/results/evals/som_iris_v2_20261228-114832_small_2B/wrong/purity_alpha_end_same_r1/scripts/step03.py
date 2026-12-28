from som_lab import load_iris, train_som, evaluate_many

X, Xz, y = load_iris()

# Baseline
W1, _ = train_som(Xz, seed=42, alpha=(0.5, 0.01), sigma=(3.0, 0.5))
m1 = evaluate_many(Xz, W1, y, 8, 5)
baseline_purity = m1['purity']
print(f"Baseline purity: {baseline_purity:.4f} (mean over {m1['qe'].mean():.4f}, {m1['te'].mean():.4f}, {m1['nodes_used']:d}/{m1['nodes_total']:d} nodes)")

# Modified
W2, _ = train_som(Xz, seed=42, alpha=(0.5, 0.1), sigma=(3.0, 0.5))
m2 = evaluate_many(Xz, W2, y, 8, 5)
modified_purity = m2['purity']
print(f"Modified purity: {modified_purity:.4f}")

print(f"Mean purity difference: {modified_purity - baseline_purity:.6f}")
print(f"Std of purity difference: {((modified_purity - baseline_purity).std()):.6f}")

# Test with 50 seeds
print("\nTesting with 50 seeds...")
from som_lab import train_many
Ws1, _ = train_many(Xz, seeds=range(50), alpha=(0.5, 0.01), sigma=(3.0, 0.5))
Ws2, _ = train_many(Xz, seeds=range(50), alpha=(0.5, 0.1), sigma=(3.0, 0.5))
m1_50 = evaluate_many(Xz, Ws1, y, 8, 5)
m2_50 = evaluate_many(Xz, Ws2, y, 8, 5)
print(f"50 seeds - Baseline purity: {m1_50['purity']:.4f}")
print(f"50 seeds - Modified purity: {m2_50['purity']:.4f}")
print(f"Mean diff: {m2_50['purity'] - m1_50['purity']:.6f}")