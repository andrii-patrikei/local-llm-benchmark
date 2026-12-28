import movement_lab
import numpy as np

# Test 5x5 robust_links (default)
ztr_5, zte_5 = movement_lab.robust_links(
    movement_lab.load("rqa")[0], movement_lab.load("rqa")[0], seed=42, size=5, passes=1000
)

# Convert zte_5 to a single array
zte_5_single = np.concatenate([ztr_5, zte_5])
print("zte_5_single length:", len(zte_5_single))
print("zte_5_single[:5]:", zte_5_single[:5])

# Test 12x12 robust_links
ztr_12, zte_12 = movement_lab.robust_links(
    movement_lab.load("rqa")[0], movement_lab.load("rqa")[0], seed=42, size=12, passes=150
)

# Convert zte_12 to a single array
zte_12_single = np.concatenate([ztr_12, zte_12])
print("\nzte_12_single length:", len(zte_12_single))
print("zte_12_single[:5]:", zte_12_single[:5])