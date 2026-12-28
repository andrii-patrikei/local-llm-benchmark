import movement_lab as ml
import numpy as np

# Let me try a different interpretation: test if groups from 'vy' children can classify 'non-vy' children
# This interprets "adults" as the non-vy prefixed children

# First, let me understand the data structure better
X, y, child = ml.load("rqa")

# Split by prefix
vy_names = np.array(['vy10', 'vy12', 'vy14', 'vy15', 'vy19', 'vy20', 'vy21'])
vy_children = np.array([c in vy_names for c in child])
non_vy_children = ~vy_children

print(f"vy children: {np.sum(vy_children)}")
print(f"non-vy children: {np.sum(non_vy_children)}")

# Get their indices
vy_indices = np.where(vy_children)[0]
non_vy_indices = np.where(non_vy_children)[0]

print(f"vy indices: {vy_indices}")
print(f"non-vy indices: {non_vy_indices}")

# Check if vy children have different tasks
vy_tasks = y[vy_indices]
non_vy_tasks = y[non_vy_indices]
print(f"\nvy tasks: {np.unique(vy_tasks)}")
print(f"non-vy tasks: {np.unique(non_vy_tasks)}")