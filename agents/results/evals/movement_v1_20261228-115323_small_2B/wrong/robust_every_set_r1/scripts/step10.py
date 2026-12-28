import movement_lab

# Debug: check what's happening in load
for set_name in movement_lab.SETS:
    X, y, child = movement_lab.load("rqa")
    print(f"Loaded rqa: X shape = {X.shape}")
    break