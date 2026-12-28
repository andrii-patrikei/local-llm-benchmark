from som_lab import load_iris, train_som, evaluate, node_species
import numpy as np

# Load data
X, Xz, y = load_iris()
print("Species distribution in Xz:")
print(y[:50])

# Check node species distribution with all 4 features
W, _ = train_som(Xz, seed=42)
species_counts = np.bincount(node_species(Xz, W, y), minlength=4)
print("\nSpecies counts for all 4 features:")
print("Node species count:", species_counts)
print("Max species per node:", species_counts.max())
print("Nodes with 0 species:", np.where(species_counts == 0)[0])

# Check node species distribution with first 3 features (Sepal.Length, Sepal.Width, Petal.Length)
Xz3 = Xz[:, :3]
W3, _ = train_som(Xz3, seed=42)
species_counts3 = np.bincount(node_species(Xz3, W3, y), minlength=4)
print("\nSpecies counts for first 3 features:")
print("Node species count:", species_counts3)
print("Max species per node:", species_counts3.max())
print("Nodes with 0 species:", np.where(species_counts3 == 0)[0])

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
# Get BMU for versicolor and virginica
versicolor_mask = y == 'versicolor'
virginica_mask = y == 'virginica'

W3, _ = train_som(Xz3, seed=42)
versicolor_bmu3 = node_species(Xz3, W3, y)
virginica_bmu3 = node_species(Xz3, W3, y)

print("Versicolor BMU indices:", versicolor_bmu3[versicolor_mask].unique())
print("Virginica BMU indices:", virginica_bmu3[virginica_mask].unique())

print("\nVersicolor BMU distribution:", np.bincount(versicolor_bmu3[versicolor_mask]))
print("Virginica BMU distribution:", np.bincount(virginica_bmu3[virginica_mask]))