from som_lab import load_iris, train_som, evaluate, node_species
import numpy as np

# Load data
X, Xz, y = load_iris()
print("Species distribution in Xz:")
print(y[:50])

# Check species distribution with last 3 features
Xz4 = Xz[:, :4]
W4, _ = train_som(Xz4, seed=42)

# Get node species
species = node_species(Xz4, W4, y)
print("\nSpecies for each node:")
print(species)

# Get species count array
species_counts = np.bincount(species, minlength=4)
print("\nSpecies count array:")
print(species_counts)

# Check which nodes have 0 species
print("\nNodes with 0 species:", np.where(species_counts == 0)[0])

# Check purity
m = evaluate(Xz4, W4, y, 8, 5)
print("Purity:", m["purity"])