import sys
import os

# Check the actual working directory
print("Working directory:", os.getcwd())

# The module should be importable from here
try:
    import movement_lab
    print("movement_lab imported successfully")
    print("Module location:", os.path.dirname(os.path.abspath(__file__)))
except Exception as e:
    print(f"Error: {e}")