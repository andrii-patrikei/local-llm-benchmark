import os, numpy as np
for root, dirs, files in os.walk('.'):
    if 'tmp' in root: continue
    for f in files:
        print(root, f)
print("npz files:", [f for f in os.listdir() if f.endswith('.npz')])