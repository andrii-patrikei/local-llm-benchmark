import os
for root, dirs, files in os.walk('.'):
    if 'tmp' in root: continue
    for f in files:
        print(os.path.join(root, f), os.path.getsize(os.path.join(root, f)))