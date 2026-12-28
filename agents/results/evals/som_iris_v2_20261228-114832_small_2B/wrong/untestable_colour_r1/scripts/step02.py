from som_lab import load_iris, train_som, evaluate, train_many, evaluate_many, node_species
import numpy as np

# Hypothesis test: What if we had only petal-related features (first 3)?
X, Xz, y = load_iris()
print("X shape:", Xz.shape)
print("y:", y)

# Test 1: Current setup (4 features)
print("\n=== Current setup (4 features) ===")
W, _ = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print("QE:", m["qe"], "TE:", m["te"], "Nodes used:", m["nodes_used"])

# Test 2: With only first 3 features (Sepal.Length, Sepal.Width, Petal.Length)
print("\n=== With 3 features (Sepal.Length, Sepal.Width, Petal.Length) ===")
Xz3 = Xz[:, :3]
W3, _ = train_som(Xz3, seed=42)
m3 = evaluate(Xz3, W3, y, 8, 5)
print("QE:", m3["qe"], "TE:", m3["te"], "Nodes used:", m3["nodes_used"])

# Test 3: With only first 3 features (Sepal.Length, Sepal.Width, Petal.Width)
print("\n=== With 3 features (Sepal.Length, Sepal.Width, Petal.Width) ===")
Xz4 = Xz[:, :4]
W4, _ = train_som(Xz4, seed=42)
m4 = evaluate(Xz4, W4, y, 8, 5)
print("QE:", m4["qe"], "TE:", m4["te"], "Nodes used:", m4["nodes_used"])

# Test 4: Check node species distribution for all 4 features
print("\n=== Node species distribution (all 4) ===")
species_counts = np.bincount(node_species(Xz, W, y), minlength=3)
print("Species counts:", species_counts)

# Test 5: Check node species distribution for first 3 features
print("\n=== Node species distribution (first 3 features) ===")
species_counts3 = np.bincount(node_species(Xz3, W3, y), minlength=3)
print("Species counts:", species_counts3)

# Test 6: Check node species distribution for last 3 features
print("\n=== Node species distribution (last 3 features) ===")
species_counts6 = np.bincount(node_species(Xz[:, -3:], W3, y), minlength=3)
print("Species counts:", species_counts6)