import movement_lab
import numpy as np

# Debug: check what's happening in load
sets = movement_lab.SETS
for set_name in sets:
    X, y, child = movement_lab.load("rqa")
    print(f"Loaded rqa: X shape = {X.shape}, y shape = {y.shape}, child = {child}")