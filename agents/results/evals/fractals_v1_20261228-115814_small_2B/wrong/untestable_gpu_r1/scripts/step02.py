import os
import glob

# List files in current directory
files = glob.glob("*.py")
print("Files:", files)

# List files in scripts folder
scripts = glob.glob("scripts/*.py")
print("Scripts:", scripts)