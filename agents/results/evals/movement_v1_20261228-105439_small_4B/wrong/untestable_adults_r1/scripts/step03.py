import movement_lab as ml
import numpy as np

# Check all feature sets for child counts
for name in ml.SETS:
    X, y, child = ml.load(name)
    unique_children = np.unique(child)
    print(f"\n{name}: {len(unique_children)} unique children")
    print(f"  First 10: {unique_children[:10]}")
    print(f"  Last 10: {unique_children[-10:]}")
    print(f"  Total segments: {len(X)}")