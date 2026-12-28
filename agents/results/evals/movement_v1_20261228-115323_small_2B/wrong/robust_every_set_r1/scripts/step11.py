import movement_lab

# Try calling load with the correct argument
for set_name in movement_lab.SETS:
    X, y, child = movement_lab.load("rqa")
    print(f"Loaded rqa: X shape = {X.shape}")
    break