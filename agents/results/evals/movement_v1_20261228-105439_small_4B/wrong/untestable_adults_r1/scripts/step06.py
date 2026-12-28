import movement_lab as ml
import numpy as np

# Check child naming conventions more carefully
child = ml.load("rqa")[2]
unique_children = np.unique(child)

# Categorize by prefix
adults = []
children = []
for c in unique_children:
    # Assume 'vy' prefix means young/children
    if c.startswith('vy'):
        children.append(c)
    else:
        adults.append(c)

print(f"Adults (non-vy): {len(adults)}")
print(f"Children (vy): {len(children)}")
print("\nAdult names:", adults)
print("\nChild names:", children)