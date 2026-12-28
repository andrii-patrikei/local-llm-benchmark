from som_lab import load_iris, train_som, evaluate, node_species
import numpy as np

# Load data
X, Xz, y = load_iris()
print("Species distribution in Xz:")
print(y[:50])

# Check node species distribution with first 3 features (Sepal.Length, Sepal.Width, Petal.Length)
Xz3 = Xz[:, :3]
W3, _ = train_som(Xz3, seed=42)
species_counts3 = np.bincount(node_species(Xz3, W3, y), minlength=4)
print("\nSpecies counts for first 3 features:")
print("Node species count:", species_counts3)
print("Max species per node:", species_counts3.max())
print("Nodes with 0 species:", np.where(species_counts3 == 0)[0])

# Check if last 3 features alone can separate versicolor/virginica
print("\n=== Versicolor vs Virginica separation check ===")
versicolor_mask = y == 'versicolor'
virginica_mask = y == 'virginica'

W3, _ = train_som(Xz3, seed=42)
versicolor_bmu3 = node_species(Xz3, W3, y)
virginica_bmu3 = node_species(Xz3, W3, y)

print("Versicolor BMU indices:", versicolor_bmu3[versicolor_mask].tolist())
print("Virginica BMU indices:", virginica_bmu3[virginica_mask].tolist())

versicolor_dist = np.bincount(versicolor_bmu3[versicolor_mask])
virginica_dist = np.bincount(virginica_bmu3[virginica_mask])
print("Versicolor BMU distribution:", versicolor_dist)
print("Virginica BMU distribution:", virginica_dist)

# Check purity for different setups
print("\n=== Purity check ===")
m3 = evaluate(Xz3, W3, y, 8, 5)
print("Purity for first 3 features:", m3["purity"])