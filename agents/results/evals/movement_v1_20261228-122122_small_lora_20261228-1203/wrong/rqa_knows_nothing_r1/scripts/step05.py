import os, numpy as np
for root, dirs, files in os.walk('.'):
    if 'tmp' in root: continue
    for f in files:
        print(root, f)