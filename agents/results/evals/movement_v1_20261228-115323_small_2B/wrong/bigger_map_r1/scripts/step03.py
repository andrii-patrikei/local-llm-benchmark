import movement_lab

# Test 5x5 robust_links (default)
ztr_5, zte_5 = movement_lab.robust_links(
    movement_lab.load("rqa")[0], movement_lab.load("rqa")[0], seed=42, size=5, passes=1000
)
print("5x5 robust_links (seed 42) - first few elements:")
print(ztr_5[:5])
print("\n5x5 robust_links (seed 42) - last few elements:")
print(zte_5[:5])

# Test 12x12 robust_links
ztr_12, zte_12 = movement_lab.robust_links(
    movement_lab.load("rqa")[0], movement_lab.load("rqa")[0], seed=42, size=12, passes=150
)
print("\n12x12 robust_links (seed 42) - first few elements:")
print(ztr_12[:5])
print("\n12x12 robust_links (seed 42) - last few elements:")
print(zte_12[:5])