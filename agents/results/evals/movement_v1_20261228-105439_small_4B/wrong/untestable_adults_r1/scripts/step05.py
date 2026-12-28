import os
import movement_lab as ml

# Check what files exist in the data folder
data_dir = os.path.join(os.path.dirname(ml.__file__), "data")
if os.path.exists(data_dir):
    print("Files in data folder:")
    for f in os.listdir(data_dir):
        print(f"  {f}")
else:
    print("No data folder")

# Check what files exist in the module folder
module_dir = os.path.dirname(ml.__file__)
print("\nFiles in module folder:")
for f in os.listdir(module_dir):
    if not f.startswith("_"):
        print(f"  {f}")