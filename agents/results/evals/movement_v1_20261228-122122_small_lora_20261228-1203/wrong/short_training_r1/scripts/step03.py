import os, numpy as np, movement_lab as ml
for p in os.listdir('.'):
    print(p)
    if os.path.isfile(p):
        print(' ', p, ' size', os.path.getsize(p))
        try:
            with np.load(p) as f: print(' ', p, ' keys', list(f.keys()))
        except Exception as e: print(' ', p, ' load fail', e)
print('load movement_dev npz')
with np.load('movement_dev.npz') as f:
    for k in f: print(k)
