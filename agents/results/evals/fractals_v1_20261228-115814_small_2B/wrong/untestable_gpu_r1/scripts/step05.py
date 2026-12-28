import os
import glob

# List all Python files
for f in glob.glob("*.py"):
    print(f, os.path.dirname(f))