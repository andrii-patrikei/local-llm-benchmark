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

# Count how many samples per node
sample_counts = np.bincount(species, minlength=4)
print("\nSample count per node:", sample_counts)

# Check purity
m = evaluate(Xz4, W4, y, 8, 5)
print("Purity:", m["purity"])

# Check TE
te = evaluate(Xz4, W4, y, 8, 5)["te"]
print("TE:", te)

# Check QE
qe = evaluate(Xz4, W4, y, 8, 5)["qe"]
print("QE:", qe)