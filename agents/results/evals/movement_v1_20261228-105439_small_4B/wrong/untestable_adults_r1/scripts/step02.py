import movement_lab as ml
import numpy as np

# Check the data structure
X, y, child = ml.load("rqa")
print("Number of rows:", len(X))
print("Unique children:", np.unique(child))
print("Child counts per child:")
for c in np.unique(child):
    print(f"  {c}: {np.sum(child == c)}")
print("\nUnique tasks:", np.unique(y))
print("Task counts:")
for t in np.unique(y):
    print(f"  {t}: {np.sum(y == t)}")