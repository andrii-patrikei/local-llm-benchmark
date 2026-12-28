import os
import glob

# Find all som_lab.py files
som_lab_files = glob.glob("som_lab.py")
print("som_lab.py files:", som_lab_files)

# Read the first one
if som_lab_files:
    with open(som_lab_files[0], 'r') as f:
        content = f.read()
        print("First som_lab.py has", len(content), "bytes")