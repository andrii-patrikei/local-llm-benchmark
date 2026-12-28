import movement_lab
import numpy as np

# Check child names across sets
for s in movement_lab.SETS:
    X, y, child = movement_lab.load(s)
    print(f"{s}: {len(child)} children, unique: {len(np.unique(child))}")
    print(f"  First 10: {child[:10]}")