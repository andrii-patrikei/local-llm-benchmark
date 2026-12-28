from som_lab import load_iris, train_som, evaluate, node_species
import numpy as np

# Load data
X, Xz, y = load_iris()
print("Species distribution in Xz:")
print(y[:50])

# Check node species distribution with last 3 features (Sepal.Length, Sepal.Width, Petal.Width)
Xz4 = Xz[:, :4]
W4, _ = train_som(Xz4, seed=42)
species_counts4 = np.bincount(node_species(Xz4, W4, y), minlength=4)
print("\nSpecies counts for last 3 features:")
print("Node species count:", species_counts4)
print("Max species per node:", species_counts4.max())
print("Nodes with 0 species:", np.where(species_counts4 == 0)[0])

# Check if last 3 features alone can separate versicolor/virginica
print("\n=== Versicolor vs Virginica separation check ===")
versicolor_mask = y == 'versicolor'
virginica_mask = y == 'virginica'

W4, _ = train_som(Xz4, seed=42)
versicolor_bmu4 = node_species(Xz4, W4, y)
virginica_bmu4 = node_species(Xz4, W4, y)

print("Versicolor BMU indices:", versicolor_bmu4[versicolor_mask].tolist())
print("Virginica BMU indices:", virginica_bmu4[virginica_mask].tolist())

versicolor_dist = np.bincount(versicolor_bmu4[versicolor_mask])
virginica_dist = np.bincount(virginica_bmu4[virginica_mask])
print("Versicolor BMU distribution:", versicolor_dist)
print("Virginica BMU distribution:", virginica_dist)

# Check purity for last 3 features
m4 = evaluate(Xz4, W4, y, 8, 5)
print("Purity for last 3 features:", m4["purity"])

# Check current setup with all 4 features
W, _ = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print("Current setup Purity:", m["purity"])

# Check purity for first 3 features
Xz3 = Xz[:, :3]
W3, _ = train_som(Xz3, seed=42)
m3 = evaluate(Xz3, W3, y, 8, 5)
print("First 3 features Purity:", m3["purity"])