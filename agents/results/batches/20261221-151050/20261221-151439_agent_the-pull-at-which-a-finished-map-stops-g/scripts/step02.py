import os
for root, dirs, files in os.walk('.'):
    if 'tmp' in root: continue
    print(root, dirs[:5], [f for f in files][:20])