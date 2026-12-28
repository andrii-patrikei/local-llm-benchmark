import movement_lab as ml
import numpy as np

# Check child naming conventions to see if they indicate age groups
child = ml.load("rqa")[2]
unique_children = np.unique(child)

# Count by prefix
prefixes = {}
for c in unique_children:
    prefix = c[:2]
    prefixes[prefix] = prefixes.get(prefix, 0) + 1

print("Children by prefix:")
for prefix, count in sorted(prefixes.items()):
    print(f"  {prefix}: {count}")

# Print some sample children from each group
print("\nSample children:")
for prefix in sorted(prefixes.keys()):
    samples = [c for c in unique_children if c.startswith(prefix)][:3]
    print(f"  {prefix}: {samples}")