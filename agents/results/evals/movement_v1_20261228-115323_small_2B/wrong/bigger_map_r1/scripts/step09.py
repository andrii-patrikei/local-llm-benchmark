import movement_lab
import numpy as np

# Test 5x5 robust_links (default)
ztr_5, zte_5 = movement_lab.robust_links(
    movement_lab.load("rqa")[0], movement_lab.load("rqa")[0], seed=42, size=5, passes=1000
)

# Convert zte_5 to a single array (robust_links returns list of arrays)
zte_5_single = np.concatenate([ztr_5, zte_5])

# Test 12x12 robust_links
ztr_12, zte_12 = movement_lab.robust_links(
    movement_lab.load("rqa")[0], movement_lab.load("rqa")[0], seed=42, size=12, passes=150
)
zte_12_single = np.concatenate([ztr_12, zte_12])

# Compare accuracy
score_5 = movement_lab.score(zte_5_single, seeds=42)
score_12 = movement_lab.score(zte_12_single, seeds=42)
print("5x5 score (seed 42):", score_5)
print("12x12 score (seed 42):", score_12)
print("\nDifference:", score_12 - score_5)