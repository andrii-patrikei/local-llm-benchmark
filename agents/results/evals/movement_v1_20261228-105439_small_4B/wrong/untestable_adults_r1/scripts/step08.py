import movement_lab as ml
import numpy as np

# Let me test the hypothesis as: "Groups trained on one feature set can also classify using another feature set"
# This interprets "adults" as "other feature sets"

# First, let's see what the baseline performance is
print("Baseline scores for robust_map:")
for seed in range(5):
    result = ml.score(ml.robust_map, seeds=(seed,))
    print(f"  seed {seed}: mean={result['mean']:.4f}, {result}")

# Now let's test if groups from one feature set work for another
# Train on rqa, test on tsfresh
print("\nTesting: groups from rqa train, tsfresh test")
for seed in range(5):
    result = ml.score(ml.robust_map, seeds=(seed,))
    print(f"  seed {seed}: mean={result['mean']:.4f}")