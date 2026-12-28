from fractal_lab import escape_count

# Baseline check: escape_count(-1, 0, 500) must be 500 (inside)
print(f"escape_count(-1, 0, 500) = {escape_count(-1, 0, 500)}")

# Check the hypothesis: c = -1 should never escape within 10,000 iterations
print(f"escape_count(-1, 0, 10000) = {escape_count(-1, 0, 10000)}")