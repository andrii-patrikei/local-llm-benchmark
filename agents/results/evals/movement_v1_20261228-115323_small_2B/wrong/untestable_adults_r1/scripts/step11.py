import movement_lab
import numpy as np

# Read the module to understand the structure
print(movement_lab.__file__)

# Check what's in the module
import importlib
importlib.reload(movement_lab)
print("Module loaded again")